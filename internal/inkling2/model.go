package inkling2

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/vseplet/bottlenet/internal/safetensors"
)

type Profile struct {
	Tokens      int
	Attn        time.Duration
	AttnQKV     time.Duration
	AttnCPU     time.Duration
	AttnWO      time.Duration
	MoEPinned   time.Duration
	MoEOuter    time.Duration
	CacheRecord time.Duration
	Unembed     time.Duration
	Other       time.Duration
	OuterHits   int
	OuterTotal  int
	CorePre     time.Duration
	CoreMoe     time.Duration
	CorePost    time.Duration
}

type LayerWeights struct {
	Phys         int
	Attn         *AttentionWeights
	AttnResQuery [][]float32 // nil for layer 0; [1][dim] for SWA; [3][dim] for Global
	MLPResQuery  []float32
	MLPNorm      []float32
	MLPConvW     []float32
	Router       *Matrix
	RouterBias   []float32
	ExpertKind   WeightKind
	W13Name      string
	W13ScaleName string
	W13Amax      []float32
	W13Denom     float32
	W2Name       string
	W2ScaleName  string
	W2Amax       []float32
	W2Denom      float32
	Controllers  [4]*LoopController // 0:attn(Q), 1:k, 2:v, 3:mlp (only for core_start..core_end-1)
	MsgQueries   [4][]float32       // Q, K, V, FFN cross-pass queries
	Experts      []*ExpertPair      // cached/lazy expert wrappers
}

type ExpertPair struct {
	W13 *Matrix
	W2  *Matrix
}

type LayerCache struct {
	Attn    *AttentionCache
	MLPConv *ConvState
}

type Model struct {
	store           safetensors.Store
	c               *Config
	embed           *Matrix
	embedNorm       []float32
	norm            []float32
	unembed         *Matrix
	outputResQuery  []float32
	layers          []*LayerWeights
	caches          []*LayerCache
	expertCache     *ExpertCache
	Prof            Profile
	pos             int
	pinnedBytes     int64
	scrNormed       []float32
	scrRouterLogits []float32
	scrMoeOut       []float32
	gpuCore         *gpuCoreState
	LastTargets     [4][]float32
	CaptureTargets  bool
	log             func(string)
}

// SetLog installs a progress logger. Prefill writes one line per chunk and
// per phase (outer layers, each core pass). A nil logger stays silent.
func (m *Model) SetLog(fn func(string)) {
	m.log = fn
}

func (m *Model) logf(format string, args ...any) {
	if m.log == nil {
		return
	}
	m.log(fmt.Sprintf(format, args...))
}

func (m *Model) logPhase(done, total, chunk, nChunks int, phase string, started time.Time) {
	m.logf("prefill %d/%d  chunk %d/%d  %s  %s", done, total, chunk, nChunks, phase, time.Since(started).Round(time.Millisecond))
}

func OpenModel(store safetensors.Store, c *Config) (*Model, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	t := c.Text
	m := &Model{store: store, c: c}
	var err error
	if m.embed, err = OpenMatrix(store, "model.llm.embed.weight"); err != nil {
		return nil, err
	}
	if m.embedNorm, err = LoadVector(store, "model.llm.embed_norm.weight"); err != nil {
		return nil, err
	}
	if m.norm, err = LoadVector(store, "model.llm.norm.weight"); err != nil {
		return nil, err
	}
	if m.unembed, err = OpenMatrix(store, "model.llm.unembed.weight"); err != nil {
		return nil, err
	}
	if m.outputResQuery, err = LoadVector(store, "model.llm.attn_res.output_query"); err != nil {
		return nil, err
	}

	var crossQ, crossKV []float32
	if c.ModelType == "inkling2_loop" {
		if crossQ, err = LoadVector(store, "model.llm.middle_cycle_cross_pass_queries"); err != nil {
			return nil, err
		}
		if crossKV, err = LoadVector(store, "model.llm.middle_cycle_cross_pass_kv_queries"); err != nil {
			return nil, err
		}
	}

	m.layers = make([]*LayerWeights, t.Layers)
	for il := 0; il < t.Layers; il++ {
		lw, err := openLayerWeights(store, c, il, crossQ, crossKV)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", il, err)
		}
		m.layers[il] = lw
	}

	nSlots := c.LogicalLayers()
	m.caches = make([]*LayerCache, nSlots)
	kvDim := t.KVHeads * t.HeadDim
	for slot := 0; slot < nSlots; slot++ {
		phys := m.layerPhys(slot)
		ac := NewAttentionCache(c.IsLocalLayer(phys), t.SlidingWindowSize, kvDim, t.SConvKernelSize, t.HiddenSize)
		// Outer and post-core layers stay on the CPU attention used by stepCore.
		// The fused core batch path has its own float-Q kernels.
		ac.batchGPUAttn = false
		m.caches[slot] = &LayerCache{
			Attn:    ac,
			MLPConv: NewConvState(t.SConvKernelSize, t.HiddenSize),
		}
	}
	return m, nil
}

func openLayerWeights(store safetensors.Store, c *Config, il int, crossQ, crossKV []float32) (*LayerWeights, error) {
	t := c.Text
	lw := &LayerWeights{Phys: il}
	var err error
	if lw.Attn, err = OpenAttentionWeights(store, c, il); err != nil {
		return nil, err
	}
	if il > 0 {
		qVec, err := LoadVector(store, fmt.Sprintf("model.llm.attn_res.attn_queries.%d", il-1))
		if err != nil {
			return nil, err
		}
		nQ := len(qVec) / t.HiddenSize
		lw.AttnResQuery = make([][]float32, nQ)
		for i := 0; i < nQ; i++ {
			lw.AttnResQuery[i] = qVec[i*t.HiddenSize : (i+1)*t.HiddenSize]
		}
	}
	if lw.MLPResQuery, err = LoadVector(store, fmt.Sprintf("model.llm.attn_res.mlp_queries.%d", il)); err != nil {
		return nil, err
	}
	p := fmt.Sprintf("model.llm.layers.%d.", il)
	if lw.MLPNorm, err = LoadVector(store, p+"mlp_norm.weight"); err != nil {
		return nil, err
	}
	if lw.MLPConvW, err = LoadVector(store, p+"mlp_sconv.weight"); err != nil {
		return nil, err
	}
	if lw.Router, err = OpenMatrix(store, p+"mlp.gate.weight"); err != nil {
		return nil, err
	}
	if t.UseGateBias {
		if lw.RouterBias, err = LoadVector(store, p+"mlp.gate.bias"); err != nil {
			return nil, err
		}
	}

	lw.W13Name = p + "mlp.experts.w13_weight"
	lw.W13ScaleName = p + "mlp.experts.w13_weight_scale"
	lw.W2Name = p + "mlp.experts.w2_weight"
	lw.W2ScaleName = p + "mlp.experts.w2_weight_scale"

	if gs, ok := store.(*GGUFStore); ok {
		gs.SetRawExperts(true)
		lw.ExpertKind = KindGGML
		if lw.W13Amax, err = LoadVector(store, p+"mlp.experts.w13_weight_amax"); err != nil {
			return nil, err
		}
		if lw.W2Amax, err = LoadVector(store, p+"mlp.experts.w2_weight_amax"); err != nil {
			return nil, err
		}
		w13Type, w2Type := gs.ExpertGGMLType(il)
		lw.Experts = make([]*ExpertPair, t.Experts)
		for e := 0; e < t.Experts; e++ {
			lw.Experts[e] = &ExpertPair{
				W13: OpenGGMLExpertSlice(store, lw.W13Name, w13Type, true, e, 2*t.IntermediateSize, t.HiddenSize, lw.W13Amax[e]),
				W2:  OpenGGMLExpertSlice(store, lw.W2Name, w2Type, false, e, t.HiddenSize, t.IntermediateSize, lw.W2Amax[e]),
			}
		}
	} else {
		meta, err := store.Metadata(lw.W13Name)
		if err != nil {
			return nil, err
		}
		if meta.DType == "U8" {
			lw.ExpertKind = KindNVFP4
			if lw.W13Amax, err = LoadVector(store, p+"mlp.experts.w13_weight_amax"); err != nil {
				return nil, err
			}
			if lw.W13Denom, err = ReadF32Scalar(store, p+"mlp.experts.w13_weight_outer_scale_denominator"); err != nil {
				return nil, err
			}
			if lw.W2Amax, err = LoadVector(store, p+"mlp.experts.w2_weight_amax"); err != nil {
				return nil, err
			}
			if lw.W2Denom, err = ReadF32Scalar(store, p+"mlp.experts.w2_weight_outer_scale_denominator"); err != nil {
				return nil, err
			}
		} else {
			lw.ExpertKind = KindMXFP8
			lw.W13Denom = 1.0
			lw.W2Denom = 1.0
		}

		lw.Experts = make([]*ExpertPair, t.Experts)
		for e := 0; e < t.Experts; e++ {
			gs13 := float32(1.0)
			gs2 := float32(1.0)
			if lw.ExpertKind == KindNVFP4 {
				gs13 = lw.W13Amax[e] / lw.W13Denom
				gs2 = lw.W2Amax[e] / lw.W2Denom
			}
			lw.Experts[e] = &ExpertPair{
				W13: OpenExpertSlice(store, lw.W13Name, lw.W13ScaleName, lw.ExpertKind, e, 0, 2*t.IntermediateSize, t.HiddenSize, gs13),
				W2:  OpenExpertSlice(store, lw.W2Name, lw.W2ScaleName, lw.ExpertKind, e, 0, t.HiddenSize, t.IntermediateSize, gs2),
			}
		}
	}

	if c.ModelType == "inkling2_loop" && il >= t.Loop.CoreStart && il < t.Loop.CoreEnd {
		names := [4]string{"attn", "k", "v", "mlp"}
		for ci, cn := range names {
			cp := fmt.Sprintf("%scontrollers.%s.", p, cn)
			down, err := OpenMatrix(store, cp+"down_weight")
			if err != nil {
				return nil, err
			}
			gain, err := OpenMatrix(store, cp+"gain_weight")
			if err != nil {
				return nil, err
			}
			forget, err := OpenMatrix(store, cp+"forget_weight")
			if err != nil {
				return nil, err
			}
			lw.Controllers[ci] = &LoopController{Down: down, Gain: gain, Forget: forget}
		}
		idx := il - t.Loop.CoreStart
		lw.MsgQueries[0] = crossQ[(idx*2)*t.HiddenSize : (idx*2+1)*t.HiddenSize]
		lw.MsgQueries[3] = crossQ[(idx*2+1)*t.HiddenSize : (idx*2+2)*t.HiddenSize]
		lw.MsgQueries[1] = crossKV[(idx*2)*t.HiddenSize : (idx*2+1)*t.HiddenSize]
		lw.MsgQueries[2] = crossKV[(idx*2+1)*t.HiddenSize : (idx*2+2)*t.HiddenSize]
	}
	return lw, nil
}

// ConfigureMemory pins hot weights within budgetBytes:
// 1. All 24 layers' attention, routers, and loop controllers (~1.32 GB)
// 2. unembed.weight (~0.93 GB)
// 3. Looped core experts (layers 6..17, ~6.88 GB)
// 4. Any remaining budget goes to outer layers' experts.
func (m *Model) ConfigureMemory(budgetBytes int64) error {
	var used int64
	pin := func(mat *Matrix) error {
		if mat == nil {
			return nil
		}
		b := mat.Bytes()
		if used+b > budgetBytes {
			return nil
		}
		if err := mat.Pin(); err != nil {
			return err
		}
		used += b
		return nil
	}

	for _, lw := range m.layers {
		for _, mat := range lw.Attn.Matrices() {
			if err := pin(mat); err != nil {
				return err
			}
		}
		lw.Attn.PackPinned()
		if err := pin(lw.Router); err != nil {
			return err
		}
		for _, ctrl := range lw.Controllers {
			if ctrl != nil {
				for _, mat := range []*Matrix{ctrl.Down, ctrl.Gain, ctrl.Forget} {
					if err := pin(mat); err != nil {
						return err
					}
				}
			}
		}
	}
	if err := pin(m.unembed); err != nil {
		return err
	}
	m.unembed.QuantizeQ8()

	// Recompute actual pinned bytes after in-place Q8_0 compaction so ExpertCache gets the freed RAM.
	used = 0
	for _, lw := range m.layers {
		if lw.Attn.QPacked != nil {
			used += lw.Attn.QPacked.Bytes()
		}
		if lw.Attn.KPacked != nil {
			used += lw.Attn.KPacked.Bytes()
		}
		if lw.Attn.VPacked != nil {
			used += lw.Attn.VPacked.Bytes()
		}
		if lw.Attn.WO != nil && lw.Attn.WO.IsPinned() {
			used += lw.Attn.WO.Bytes()
		}
		if lw.Router != nil && lw.Router.IsPinned() {
			used += lw.Router.Bytes()
		}
		for _, ctrl := range lw.Controllers {
			if ctrl != nil {
				for _, mat := range []*Matrix{ctrl.Down, ctrl.Gain, ctrl.Forget} {
					if mat.IsPinned() {
						used += mat.Bytes()
					}
				}
			}
		}
	}
	if m.unembed != nil && m.unembed.IsPinned() {
		used += m.unembed.Bytes()
	}

	// Pin looped core experts first (they execute 3x per token), then outer experts if budget allows.
	if m.c.ModelType == "inkling2_loop" {
		for il := m.c.Text.Loop.CoreStart; il < m.c.Text.Loop.CoreEnd; il++ {
			for _, ep := range m.layers[il].Experts {
				if used+ep.W13.Bytes()+ep.W2.Bytes() > budgetBytes {
					break
				}
				if err := pin(ep.W13); err != nil {
					return err
				}
				if err := pin(ep.W2); err != nil {
					return err
				}
			}
		}
		for il := 0; il < m.c.Text.Layers; il++ {
			if il >= m.c.Text.Loop.CoreStart && il < m.c.Text.Loop.CoreEnd {
				continue
			}
			for _, ep := range m.layers[il].Experts {
				if used+ep.W13.Bytes()+ep.W2.Bytes() > budgetBytes {
					break
				}
				if err := pin(ep.W13); err != nil {
					return err
				}
				if err := pin(ep.W2); err != nil {
					return err
				}
			}
		}
	}
	// Give all remaining budget after backbone + unembed + looped core to the
	// dynamic EMA ExpertCache so it captures the true Zipf-hot outer experts.
	if rem := budgetBytes - used; rem > 0 {
		m.expertCache = NewExpertCache(m.c.Text.Layers, m.c.Text.Experts, rem)
	}
	m.pinnedBytes = used
	m.initGPUCore()
	return nil
}

func (m *Model) PinnedBytes() int64 { return m.pinnedBytes }
func (m *Model) Pos() int           { return m.pos }

func (m *Model) Reset() {
	m.pos = 0
	for _, lc := range m.caches {
		if lc != nil {
			lc.Attn.Reset()
			lc.MLPConv.Reset()
		}
	}
}
func (s ModelSnapshot) Pos() int { return s.pos }

func (m *Model) layerPhys(slot int) int {
	if m.c.ModelType != "inkling2_loop" || slot < m.c.Text.Layers {
		return slot
	}
	l := m.c.Text.Loop
	return l.CoreStart + (slot-m.c.Text.Layers)%(l.CoreEnd-l.CoreStart)
}

func (m *Model) runLayer(slot, phys int, cur []float32, blocks *[][]float32, messages [][]float32, pos int, tau float32) ([]float32, error) {
	t := m.c.Text
	lw := m.layers[phys]
	cache := m.caches[slot]

	isOuter := m.c.ModelType != "inkling2_loop" || phys < m.c.Text.Loop.CoreStart || phys >= m.c.Text.Loop.CoreEnd

	var ffnInp []float32
	normed := allocF32(&m.scrNormed, t.HiddenSize)
	var ids []int
	var weights []float32

	if isOuter && messages == nil {
		tA := time.Now()
		ffnInp = make([]float32, t.HiddenSize)
		if gIds, gWts, ok := m.runGPUOuterAttnRouter(slot, phys, cur, blocks, pos, tau, ffnInp, normed); ok {
			m.Prof.Attn += time.Since(tA)
			ids, weights = gIds, gWts
		} else {
			ffnInp = nil
		}
	}

	if ffnInp == nil {
		inpSA := cur
		inQ, inK, inV := cur, cur, cur
		if lw.AttnResQuery != nil {
			mixed := attnResMix(*blocks, cur, lw.AttnResQuery, t.NormEps)
			if lw.Attn.IsSWA {
				inQ, inK, inV = mixed[0], mixed[0], mixed[0]
			} else {
				inQ, inK, inV = mixed[0], mixed[1], mixed[2]
			}
		}
		if messages != nil {
			var err error
			if inQ, err = lw.Controllers[0].Apply(inQ, messages[0], t.NormEps); err != nil {
				return nil, err
			}
			if inK, err = lw.Controllers[1].Apply(inK, messages[1], t.NormEps); err != nil {
				return nil, err
			}
			if inV, err = lw.Controllers[2].Apply(inV, messages[2], t.NormEps); err != nil {
				return nil, err
			}
		}

		tA := time.Now()
		attnOut, err := lw.Attn.ForwardStep(m.c, cache.Attn, inQ, inK, inV, pos, tau, &m.Prof)
		m.Prof.Attn += time.Since(tA)
		if err != nil {
			return nil, err
		}
		if phys%t.AttnResBlockSize == 0 {
			*blocks = append(*blocks, inpSA)
			cur = attnOut
		} else {
			cur = make([]float32, t.HiddenSize)
			for i := range cur {
				cur[i] = inpSA[i] + attnOut[i]
			}
		}

		ffnInp = cur
		ffnIn := attnResMix(*blocks, cur, [][]float32{lw.MLPResQuery}, t.NormEps)[0]
		if messages != nil {
			ffnIn, err = lw.Controllers[3].Apply(ffnIn, messages[3], t.NormEps)
			if err != nil {
				return nil, err
			}
		}
		rmsNorm(normed, ffnIn, lw.MLPNorm, t.NormEps)

		routerLogits := allocF32(&m.scrRouterLogits, t.Experts)
		if err := lw.Router.MatVec(normed, routerLogits); err != nil {
			return nil, err
		}
		ids, weights = routeExperts(routerLogits, lw.RouterBias, t.ActiveExperts, t.RouteScale)
	}
	tM := time.Now()
	moeOut := allocF32(&m.scrMoeOut, t.HiddenSize)
	clear(moeOut)
	allPinned := true
	for _, eid := range ids {
		pinned := lw.Experts[eid].W13.IsPinned() && lw.Experts[eid].W2.IsPinned()
		if isOuter {
			m.Prof.OuterTotal++
			if pinned {
				m.Prof.OuterHits++
			}
		}
		if !pinned {
			allPinned = false
		}
	}

	var firstErr error
	var streamed []StreamedExpert
	k := len(ids)
	w13Rows := 2 * t.IntermediateSize
	if allPinned {
		allIdxs := make([]int, k)
		for i := range allIdxs {
			allIdxs[i] = i
		}
		if !metalRunMoEBatch(lw.Experts, nil, allIdxs, ids, normed, weights, moeOut, t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap) {
			// Unified GCD batch across all k pinned experts (2 CGO calls total!).
			w13All := make([]float32, k*w13Rows)
			w13Jobs := make([]matBatchJob, k)
			for idx, eid := range ids {
				w13Jobs[idx] = matBatchJob{m: lw.Experts[eid].W13, x: normed, out: w13All[idx*w13Rows : (idx+1)*w13Rows]}
			}
			runPinnedBatch(w13Jobs)
			actAll := make([]float32, k*t.IntermediateSize)
			for idx := 0; idx < k; idx++ {
				situ(actAll[idx*t.IntermediateSize:(idx+1)*t.IntermediateSize], w13All[idx*w13Rows:(idx+1)*w13Rows], t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
			}
			w2All := make([]float32, k*t.HiddenSize)
			w2Jobs := make([]matBatchJob, k)
			for idx, eid := range ids {
				w2Jobs[idx] = matBatchJob{m: lw.Experts[eid].W2, x: actAll[idx*t.IntermediateSize : (idx+1)*t.IntermediateSize], out: w2All[idx*t.HiddenSize : (idx+1)*t.HiddenSize]}
			}
			runPinnedBatch(w2Jobs)
			for idx := 0; idx < k; idx++ {
				wt := weights[idx]
				eOut := w2All[idx*t.HiddenSize : (idx+1)*t.HiddenSize]
				for i, v := range eOut {
					moeOut[i] += wt * v
				}
			}
		}
	} else {
		// Overlap ALL cold SSD reads (W13 + W2 in parallel into Metal-shared buffers!) with pinned expert GPU compute!
		var pinnedIdxs, coldIdxs []int
		for idx, eid := range ids {
			if lw.Experts[eid].W13.IsPinned() && lw.Experts[eid].W2.IsPinned() {
				pinnedIdxs = append(pinnedIdxs, idx)
			} else {
				coldIdxs = append(coldIdxs, idx)
			}
		}

		streamed = make([]StreamedExpert, k)
		var wg sync.WaitGroup
		var mu sync.Mutex
		for _, idx := range coldIdxs {
			eid := ids[idx]
			ep := lw.Experts[eid]
			wg.Add(2)
			go func(idx, eid int, m *Matrix) {
				defer wg.Done()
				rb, sb, err := m.ReadFull()
				if err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					return
				}
				streamed[idx].ID = eid
				streamed[idx].W13RawBuf = rb
				streamed[idx].W13ScaleBuf = sb
			}(idx, eid, ep.W13)
			go func(idx, eid int, m *Matrix) {
				defer wg.Done()
				rb, sb, err := m.ReadFull()
				if err != nil {
					mu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					mu.Unlock()
					return
				}
				streamed[idx].ID = eid
				streamed[idx].W2RawBuf = rb
				streamed[idx].W2ScaleBuf = sb
			}(idx, eid, ep.W2)
		}

		// While NVMe fetches cold experts, compute all pinned experts on Metal GPU (or GCD fallback).
		if np := len(pinnedIdxs); np > 0 {
			if !metalRunMoEBatch(lw.Experts, nil, pinnedIdxs, ids, normed, weights, moeOut, t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap) {
				w13All := make([]float32, np*w13Rows)
				w13Jobs := make([]matBatchJob, np)
				for i, idx := range pinnedIdxs {
					w13Jobs[i] = matBatchJob{m: lw.Experts[ids[idx]].W13, x: normed, out: w13All[i*w13Rows : (i+1)*w13Rows]}
				}
				runPinnedBatch(w13Jobs)
				actAll := make([]float32, np*t.IntermediateSize)
				for i := 0; i < np; i++ {
					situ(actAll[i*t.IntermediateSize:(i+1)*t.IntermediateSize], w13All[i*w13Rows:(i+1)*w13Rows], t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
				}
				w2All := make([]float32, np*t.HiddenSize)
				w2Jobs := make([]matBatchJob, np)
				for i, idx := range pinnedIdxs {
					w2Jobs[i] = matBatchJob{m: lw.Experts[ids[idx]].W2, x: actAll[i*t.IntermediateSize : (i+1)*t.IntermediateSize], out: w2All[i*t.HiddenSize : (i+1)*t.HiddenSize]}
				}
				runPinnedBatch(w2Jobs)
				for i, idx := range pinnedIdxs {
					wt := weights[idx]
					eOut := w2All[i*t.HiddenSize : (i+1)*t.HiddenSize]
					for j, v := range eOut {
						moeOut[j] += wt * v
					}
				}
			}
		}

		// Wait for cold SSD reads, then execute all cold experts on Metal GPU (zero copy!).
		wg.Wait()
		if firstErr == nil && len(coldIdxs) > 0 {
			coldOut := make([]float32, t.HiddenSize)
			if metalRunMoEBatch(lw.Experts, streamed, coldIdxs, ids, normed, weights, coldOut, t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap) {
				for j, v := range coldOut {
					moeOut[j] += v
				}
			} else {
				nc := len(coldIdxs)
				w13All := make([]float32, nc*w13Rows)
				w13Jobs := make([]matBatchJob, nc)
				for i, idx := range coldIdxs {
					w13Jobs[i] = matBatchJob{
						m:        lw.Experts[ids[idx]].W13,
						rawBuf:   streamed[idx].W13RawBuf,
						scaleBuf: streamed[idx].W13ScaleBuf,
						x:        normed,
						out:      w13All[i*w13Rows : (i+1)*w13Rows],
					}
				}
				runPinnedBatch(w13Jobs)
				actAll := make([]float32, nc*t.IntermediateSize)
				for i := 0; i < nc; i++ {
					situ(actAll[i*t.IntermediateSize:(i+1)*t.IntermediateSize], w13All[i*w13Rows:(i+1)*w13Rows], t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
				}
				w2All := make([]float32, nc*t.HiddenSize)
				w2Jobs := make([]matBatchJob, nc)
				for i, idx := range coldIdxs {
					w2Jobs[i] = matBatchJob{
						m:        lw.Experts[ids[idx]].W2,
						rawBuf:   streamed[idx].W2RawBuf,
						scaleBuf: streamed[idx].W2ScaleBuf,
						x:        actAll[i*t.IntermediateSize : (i+1)*t.IntermediateSize],
						out:      w2All[i*t.HiddenSize : (i+1)*t.HiddenSize],
					}
				}
				runPinnedBatch(w2Jobs)
				for i, idx := range coldIdxs {
					wt := weights[idx]
					eOut := w2All[i*t.HiddenSize : (i+1)*t.HiddenSize]
					for j, v := range eOut {
						moeOut[j] += wt * v
					}
				}
			}
		}
	}
	if isOuter {
		m.Prof.MoEOuter += time.Since(tM)
	} else {
		m.Prof.MoEPinned += time.Since(tM)
	}
	if firstErr != nil {
		return nil, firstErr
	}
	if m.expertCache != nil && isOuter {
		tC := time.Now()
		weight := 1.0
		if lw.ExpertKind == KindMXFP8 {
			weight = 2.0
		}
		m.expertCache.RecordWithData(phys, ids, lw.Experts, streamed, weight)
		m.Prof.CacheRecord += time.Since(tC)
	}

	convOut := cache.MLPConv.StepReuse(moeOut, lw.MLPConvW, false, nil, t.SConvKernelSize, 1)
	out := make([]float32, t.HiddenSize)
	for i := range out {
		out[i] = ffnInp[i] + convOut[i]
	}
	return out, nil
}

func (m *Model) Step(token int) ([]float32, error) {
	return m.stepCore(token, true)
}

func (m *Model) stepCore(token int, computeLogits bool) ([]float32, error) {
	t := m.c.Text
	pos := m.pos
	cur := make([]float32, t.HiddenSize)
	if err := m.embed.ReadRow(token, cur); err != nil {
		return nil, err
	}
	rmsNorm(cur, cur, m.embedNorm, t.NormEps)

	ratio := float64(pos+1) / float64(t.LogScalingNFloor)
	if ratio < 1.0 {
		ratio = 1.0
	}
	tau := float32(1.0) + t.LogScalingAlpha*float32(math.Log(ratio))

	var blocks [][]float32
	if m.c.ModelType != "inkling2_loop" {
		for il := 0; il < m.c.Text.Layers; il++ {
			var err error
			if cur, err = m.runLayer(il, il, cur, &blocks, nil, pos, tau); err != nil {
				return nil, err
			}
		}
	} else {
		l := t.Loop
		outerPreOK := false
		if !m.CaptureTargets {
			tOuter0 := time.Now()
			if nextCur, nextBlocks, ok := m.runGPUOuterPass(0, l.CoreStart, cur, blocks, pos, tau); ok {
				cur, blocks = nextCur, nextBlocks
				m.Prof.MoEOuter += time.Since(tOuter0)
				outerPreOK = true
			}
		}
		if !outerPreOK {
			for il := 0; il < l.CoreStart; il++ {
				if m.CaptureTargets && il == 5 {
					m.LastTargets[0] = append(m.LastTargets[0][:0], cur...)
				}
				var err error
				if cur, err = m.runLayer(il, il, cur, &blocks, nil, pos, tau); err != nil {
					return nil, err
				}
			}
		}
		var cap23, cap41 []float32
		if m.CaptureTargets {
			cap23 = allocF32(&m.LastTargets[1], t.HiddenSize)
			cap41 = allocF32(&m.LastTargets[2], t.HiddenSize)
		}
		tCore := time.Now()
		if nextCur, nextBlocks, ok := m.runGPUCorePasses(cur, blocks, pos, tau, cap23, cap41); ok {
			cur, blocks = nextCur, nextBlocks
			m.Prof.MoEPinned += time.Since(tCore)
		} else {
			prelude := cur
			preludeBlocks := append([][]float32(nil), blocks...)
			for pass := 0; pass < l.NumPasses; pass++ {
				var bank [][]float32
				var bankOut []float32
				if pass > 0 {
					bank = append([][]float32(nil), blocks[len(preludeBlocks)+1:]...)
					bankOut = cur
					cur = prelude
					blocks = append([][]float32(nil), preludeBlocks...)
				}
				for ip := l.CoreStart; ip < l.CoreEnd; ip++ {
					if m.CaptureTargets {
						if pass == 1 && ip == l.CoreStart+5 {
							m.LastTargets[1] = append(m.LastTargets[1][:0], cur...)
						}
						if pass == 2 && ip == l.CoreStart+11 {
							m.LastTargets[2] = append(m.LastTargets[2][:0], cur...)
						}
					}
					slot := ip
					if pass > 0 {
						slot = t.Layers + (pass-1)*(l.CoreEnd-l.CoreStart) + (ip - l.CoreStart)
					}
					var messages [][]float32
					if pass > 0 {
						messages = attnResMix(bank, bankOut, m.layers[ip].MsgQueries[:], t.NormEps)
					}
					var err error
					if cur, err = m.runLayer(slot, ip, cur, &blocks, messages, pos, tau); err != nil {
						return nil, err
					}
				}
			}
		}
		tOuter1 := time.Now()
		if nextCur, nextBlocks, ok := m.runGPUOuterPass(l.CoreEnd, t.Layers, cur, blocks, pos, tau); ok {
			cur, blocks = nextCur, nextBlocks
			m.Prof.MoEOuter += time.Since(tOuter1)
		} else {
			for il := l.CoreEnd; il < t.Layers; il++ {
				var err error
				if cur, err = m.runLayer(il, il, cur, &blocks, nil, pos, tau); err != nil {
					return nil, err
				}
			}
		}
	}

	m.pos++
	if !computeLogits {
		return nil, nil
	}

	finalHidden := attnResMix(blocks, cur, [][]float32{m.outputResQuery}, t.NormEps)[0]
	rmsNorm(finalHidden, finalHidden, m.norm, t.NormEps)
	if m.CaptureTargets {
		m.LastTargets[3] = append(m.LastTargets[3][:0], finalHidden...)
	}

	tU := time.Now()
	vocabPadded, _ := m.unembed.Shape()
	logits := make([]float32, vocabPadded)
	if err := m.unembed.MatVec(finalHidden, logits); err != nil {
		return nil, err
	}
	m.Prof.Unembed += time.Since(tU)
	m.Prof.Tokens++
	unpadded := t.UnpaddedVocabSize
	if unpadded <= 0 || unpadded > len(logits) {
		unpadded = len(logits)
	}
	logits = logits[:unpadded]
	if capVal := t.FinalLogitSoftcapping; capVal > 0 {
		fastSoftcap(logits, capVal)
	}
	return logits, nil
}

// Prefill processes a slice of prompt tokens in causal batches (reading shared weights
// and active experts ONCE per chunk and skipping unembed on non-final tokens).
func (m *Model) Prefill(tokens []int) ([]float32, error) {
	return m.PrefillContext(context.Background(), tokens, nil)
}

// ggufPrefillBatch selects the chunked GGUF prefill. Tests set it false to
// keep the token-at-a-time stepCore reference.
var ggufPrefillBatch = true

// ggufPrefillChunk is the GGUF batch width. An expert is selected at most once
// per token, so nb stays within METAL_GGUF_NB_MAX.
var ggufPrefillChunk = 1024

// ggufBatchIndirectMoE selects the decode indirect MoE kernel per token.
// The multi-token kernels are faster and are the default.
var ggufBatchIndirectMoE = false

// PrefillContext is Prefill with cancellation. tick, when set, runs after each
// batch chunk, and after each token of a 1–2 token tail. A tick or context
// error leaves KV valid only through the tokens already applied; the caller
// should restore or reset.
func (m *Model) PrefillContext(ctx context.Context, tokens []int, tick func(done, total int) error) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("Prefill: empty token slice")
	}
	report := func(done int) error {
		if tick == nil {
			return ctx.Err()
		}
		if err := tick(done, len(tokens)); err != nil {
			return err
		}
		return ctx.Err()
	}
	prefillStart := time.Now()
	logDone := func(done int) {
		el := time.Since(prefillStart)
		sec := el.Seconds()
		if sec < 1e-6 {
			sec = 1e-6
		}
		m.logf("prefill %d/%d  %s  %.1f tok/s", done, len(tokens), el.Round(time.Millisecond), float64(done)/sec)
	}
	if len(tokens) == 1 {
		logits, err := m.Step(tokens[0])
		if err != nil {
			return nil, err
		}
		if err := report(1); err != nil {
			return nil, err
		}
		logDone(1)
		return logits, nil
	}
	kind0 := m.layers[0].ExpertKind
	ggmlGPU := m.gpuCore != nil && len(m.layers) > 0 && (kind0 == KindGGML || kind0 == KindNVFP4)
	if ggmlGPU && !ggufPrefillBatch {
		for i := 0; i < len(tokens)-1; i++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if _, err := m.stepCore(tokens[i], false); err != nil {
				return nil, err
			}
			if err := report(i + 1); err != nil {
				return nil, err
			}
			logDone(i + 1)
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		logits, err := m.stepCore(tokens[len(tokens)-1], true)
		if err != nil {
			return nil, err
		}
		if err := report(len(tokens)); err != nil {
			return nil, err
		}
		logDone(len(tokens))
		return logits, nil
	}
	chunkSize := 32
	if ggmlGPU && ggufPrefillBatch {
		chunkSize = ggufPrefillChunk
		if chunkSize < 1 {
			chunkSize = 64
		}
	}
	t := m.c.Text
	var lastCur []float32
	var lastBlocks [][]float32
	nChunks := (len(tokens) + chunkSize - 1) / chunkSize
	m.logf("prefill start  %d tok  chunk %d", len(tokens), chunkSize)

	for start := 0; start < len(tokens); start += chunkSize {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		chunkIdx := start/chunkSize + 1
		if ggmlGPU && ggufPrefillBatch && len(tokens)-start <= 2 {
			m.logf("prefill %d/%d  chunk %d/%d  tail %d tok", start, len(tokens), chunkIdx, nChunks, len(tokens)-start)
			for i := start; i < len(tokens); i++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				logits, err := m.stepCore(tokens[i], i == len(tokens)-1)
				if err != nil {
					return nil, err
				}
				if err := report(i + 1); err != nil {
					return nil, err
				}
				logDone(i + 1)
				if i == len(tokens)-1 {
					return logits, nil
				}
			}
		}
		end := start + chunkSize
		if end > len(tokens) {
			end = len(tokens)
		}
		toks := tokens[start:end]
		B := len(toks)
		startPos := m.pos
		m.logf("prefill %d/%d  chunk %d/%d  %d tok", start, len(tokens), chunkIdx, nChunks, B)
		phaseAt := time.Now()

		curs := make([][]float32, B)
		taus := make([]float32, B)
		blockss := make([][][]float32, B)
		for b := 0; b < B; b++ {
			cur := make([]float32, t.HiddenSize)
			if err := m.embed.ReadRow(toks[b], cur); err != nil {
				return nil, err
			}
			rmsNorm(cur, cur, m.embedNorm, t.NormEps)
			curs[b] = cur
			ratio := float64(startPos+b+1) / float64(t.LogScalingNFloor)
			if ratio < 1.0 {
				ratio = 1.0
			}
			taus[b] = float32(1.0) + t.LogScalingAlpha*float32(math.Log(ratio))
		}

		if m.c.ModelType != "inkling2_loop" {
			for il := 0; il < m.c.Text.Layers; il++ {
				var err error
				if curs, err = m.runLayerBatch(il, il, curs, blockss, nil, startPos, taus); err != nil {
					return nil, err
				}
			}
			m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("layers 0-%d", t.Layers-1), phaseAt)
		} else {
			l := t.Loop
			if ggmlGPU && ggufPrefillBatch {
				// GPU-resident batched prefill: state (cur, blocks, bank) stays in Metal memory across all layers.
				if err := m.gpuPipeBegin(curs, blockss); err != nil {
					return nil, err
				}
				if !m.runGPUPipeOuterPass(0, l.CoreStart, B, startPos, taus) {
					for il := 0; il < l.CoreStart; il++ {
						if err := m.runGPUPipeLayer(true, 0, il, il, B, startPos, taus); err != nil {
							return nil, err
						}
					}
				}
				m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("outer 0-%d", l.CoreStart-1), phaseAt)
				phaseAt = time.Now()
				m.gpuPipeSavePrelude()
				for pass := 0; pass < l.NumPasses; pass++ {
					if pass > 0 {
						m.gpuPipeNextPass(true)
					}
					if !m.runGPUPipeCorePass(pass, B, startPos, taus) {
						for ip := l.CoreStart; ip < l.CoreEnd; ip++ {
							slot := ip
							if pass > 0 {
								slot = t.Layers + (pass-1)*(l.CoreEnd-l.CoreStart) + (ip - l.CoreStart)
							}
							if err := m.runGPUPipeLayer(false, pass, ip, slot, B, startPos, taus); err != nil {
								return nil, err
							}
						}
					}
					m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("core pass %d/%d", pass+1, l.NumPasses), phaseAt)
					phaseAt = time.Now()
				}
				if !m.runGPUPipeOuterPass(l.CoreEnd, t.Layers, B, startPos, taus) {
					for il := l.CoreEnd; il < t.Layers; il++ {
						if err := m.runGPUPipeLayer(true, 0, il, il, B, startPos, taus); err != nil {
							return nil, err
						}
					}
				}
				m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("outer %d-%d", l.CoreEnd, t.Layers-1), phaseAt)
				if end == len(tokens) {
					pipeCurs, pipeLastBlk, err := m.gpuPipeEnd(B)
					if err != nil {
						return nil, err
					}
					curs = pipeCurs
					blockss[B-1] = pipeLastBlk
				}
			} else {
				// Non-GGML (or GPU-core-less) prefill: runLayerBatch for every layer.
				for il := 0; il < l.CoreStart; il++ {
					var err error
					if curs, err = m.runLayerBatch(il, il, curs, blockss, nil, startPos, taus); err != nil {
						return nil, err
					}
				}
				m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("outer 0-%d", l.CoreStart-1), phaseAt)
				phaseAt = time.Now()
				preludes := make([][]float32, B)
				preludeBlocks := make([][][]float32, B)
				for b := 0; b < B; b++ {
					preludes[b] = curs[b]
					preludeBlocks[b] = append([][]float32(nil), blockss[b]...)
				}
				for pass := 0; pass < l.NumPasses; pass++ {
					var banks [][][]float32
					var bankOuts [][]float32
					if pass > 0 {
						banks = make([][][]float32, B)
						bankOuts = make([][]float32, B)
						for b := 0; b < B; b++ {
							banks[b] = append([][]float32(nil), blockss[b][len(preludeBlocks[b])+1:]...)
							bankOuts[b] = curs[b]
							curs[b] = preludes[b]
							blockss[b] = append([][]float32(nil), preludeBlocks[b]...)
						}
					}
					for ip := l.CoreStart; ip < l.CoreEnd; ip++ {
						slot := ip
						if pass > 0 {
							slot = t.Layers + (pass-1)*(l.CoreEnd-l.CoreStart) + (ip - l.CoreStart)
						}
						var msgs [][][]float32
						if pass > 0 {
							msgs = make([][][]float32, B)
							for b := 0; b < B; b++ {
								msgs[b] = attnResMix(banks[b], bankOuts[b], m.layers[ip].MsgQueries[:], t.NormEps)
							}
						}
						var err error
						if curs, err = m.runLayerBatch(slot, ip, curs, blockss, msgs, startPos, taus); err != nil {
							return nil, err
						}
					}
					m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("core pass %d/%d", pass+1, l.NumPasses), phaseAt)
					phaseAt = time.Now()
				}
				for il := l.CoreEnd; il < t.Layers; il++ {
					var err error
					if curs, err = m.runLayerBatch(il, il, curs, blockss, nil, startPos, taus); err != nil {
						return nil, err
					}
				}
				m.logPhase(start, len(tokens), chunkIdx, nChunks, fmt.Sprintf("outer %d-%d", l.CoreEnd, t.Layers-1), phaseAt)
			}
		}
		m.pos += B
		m.Prof.Tokens += B - 1
		if err := report(end); err != nil {
			return nil, err
		}
		logDone(end)
		if end == len(tokens) {
			lastCur = curs[B-1]
			lastBlocks = blockss[B-1]
		}
	}

	finalHidden := attnResMix(lastBlocks, lastCur, [][]float32{m.outputResQuery}, t.NormEps)[0]
	rmsNorm(finalHidden, finalHidden, m.norm, t.NormEps)

	m.logf("prefill logits  vocab %d", t.UnpaddedVocabSize)
	tU := time.Now()
	vocabPadded, _ := m.unembed.Shape()
	logits := make([]float32, vocabPadded)
	if err := m.unembed.MatVec(finalHidden, logits); err != nil {
		return nil, err
	}
	m.Prof.Unembed += time.Since(tU)
	m.Prof.Tokens++
	unpadded := t.UnpaddedVocabSize
	if unpadded <= 0 || unpadded > len(logits) {
		unpadded = len(logits)
	}
	logits = logits[:unpadded]
	if capVal := t.FinalLogitSoftcapping; capVal > 0 {
		fastSoftcap(logits, capVal)
	}
	return logits, nil
}

func (m *Model) runLayerBatch(slot, phys int, curs [][]float32, blockss [][][]float32, msgs [][][]float32, startPos int, taus []float32) ([][]float32, error) {
	B := len(curs)
	t := m.c.Text
	lw := m.layers[phys]
	cache := m.caches[slot]

	inpSAs := make([][]float32, B)
	inQs := make([][]float32, B)
	inKs := make([][]float32, B)
	inVs := make([][]float32, B)
	for b := 0; b < B; b++ {
		inpSAs[b] = curs[b]
		inQ, inK, inV := curs[b], curs[b], curs[b]
		if lw.AttnResQuery != nil {
			mixed := attnResMix(blockss[b], curs[b], lw.AttnResQuery, t.NormEps)
			if lw.Attn.IsSWA {
				inQ, inK, inV = mixed[0], mixed[0], mixed[0]
			} else {
				inQ, inK, inV = mixed[0], mixed[1], mixed[2]
			}
		}
		if msgs != nil {
			var err error
			if inQ, err = lw.Controllers[0].Apply(inQ, msgs[b][0], t.NormEps); err != nil {
				return nil, err
			}
			if inK, err = lw.Controllers[1].Apply(inK, msgs[b][1], t.NormEps); err != nil {
				return nil, err
			}
			if inV, err = lw.Controllers[2].Apply(inV, msgs[b][2], t.NormEps); err != nil {
				return nil, err
			}
		}
		inQs[b], inKs[b], inVs[b] = inQ, inK, inV
	}

	tA := time.Now()
	attnOuts, err := lw.Attn.ForwardBatch(m.c, cache.Attn, inQs, inKs, inVs, startPos, taus)
	m.Prof.Attn += time.Since(tA)
	if err != nil {
		return nil, err
	}

	ffnInps := make([][]float32, B)
	normeds := make([][]float32, B)
	routerLogits := make([][]float32, B)
	for b := 0; b < B; b++ {
		var cur []float32
		if phys%t.AttnResBlockSize == 0 {
			blockss[b] = append(blockss[b], inpSAs[b])
			cur = attnOuts[b]
		} else {
			cur = make([]float32, t.HiddenSize)
			for i := range cur {
				cur[i] = inpSAs[b][i] + attnOuts[b][i]
			}
		}
		ffnInps[b] = cur
		ffnIn := attnResMix(blockss[b], cur, [][]float32{lw.MLPResQuery}, t.NormEps)[0]
		if msgs != nil {
			ffnIn, err = lw.Controllers[3].Apply(ffnIn, msgs[b][3], t.NormEps)
			if err != nil {
				return nil, err
			}
		}
		normed := make([]float32, t.HiddenSize)
		rmsNorm(normed, ffnIn, lw.MLPNorm, t.NormEps)
		normeds[b] = normed
		routerLogits[b] = make([]float32, t.Experts)
	}

	if err := gpuOrCPULinearBatch(lw.Router, normeds, routerLogits); err != nil {
		return nil, err
	}

	type expRef struct {
		tok int
		wt  float32
	}
	groups := make([][]expRef, t.Experts)
	tokIDs := make([][]int, B)
	tokWts := make([][]float32, B)
	isOuter := m.c.ModelType != "inkling2_loop" || phys < m.c.Text.Loop.CoreStart || phys >= m.c.Text.Loop.CoreEnd
	for b := 0; b < B; b++ {
		ids, weights := routeExperts(routerLogits[b], lw.RouterBias, t.ActiveExperts, t.RouteScale)
		tokIDs[b] = ids
		tokWts[b] = weights
		for j, eid := range ids {
			groups[eid] = append(groups[eid], expRef{tok: b, wt: weights[j]})
			if isOuter {
				m.Prof.OuterTotal++
				if lw.Experts[eid].W13.IsPinned() && lw.Experts[eid].W2.IsPinned() {
					m.Prof.OuterHits++
				}
			}
		}
	}

	tM := time.Now()
	moeOuts := make([][]float32, B)
	for b := 0; b < B; b++ {
		moeOuts[b] = make([]float32, t.HiddenSize)
	}
	var activeEids []int
	for eid, refs := range groups {
		if len(refs) > 0 {
			activeEids = append(activeEids, eid)
		}
	}

	w13Rows := 2 * t.IntermediateSize
	streamed := make([]StreamedExpert, len(activeEids))
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error

	// NVFP4 verify stays at B <= 8. GGML prefill chunks go through the multi-token kernels.
	gpuMoEDone := false
	if len(activeEids) > 0 && (lw.ExpertKind == KindGGML || (lw.ExpertKind == KindNVFP4 && B <= 128)) {
		items := make([]verifyExpInput, len(activeEids))
		sem := make(chan struct{}, 8)
		for ai, eid := range activeEids {
			ep := lw.Experts[eid]
			refs := groups[eid]
			it := verifyExpInput{
				ep:     ep,
				tokIdx: make([]int, len(refs)),
				wts:    make([]float32, len(refs)),
			}
			for i, rf := range refs {
				it.tokIdx[i] = rf.tok
				it.wts[i] = rf.wt
			}
			if ep.W13.IsPinned() && ep.W2.IsPinned() {
				items[ai] = it
				continue
			}
			wg.Add(1)
			go func(ai, eid int, ep *ExpertPair, it verifyExpInput) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				r13, s13, err1 := ep.W13.ReadFull()
				r2, s2, err2 := ep.W2.ReadFull()
				if err1 != nil || err2 != nil {
					mu.Lock()
					if firstErr == nil {
						if err1 != nil {
							firstErr = err1
						} else {
							firstErr = err2
						}
					}
					mu.Unlock()
					return
				}
				it.raw13, it.sc13, it.raw2, it.sc2 = r13, s13, r2, s2
				items[ai] = it
				streamed[ai] = StreamedExpert{ID: eid, W13RawBuf: r13, W13ScaleBuf: s13, W2RawBuf: r2, W2ScaleBuf: s2}
			}(ai, eid, ep, it)
		}
		wg.Wait()
		ok := false
		if firstErr == nil {
			if lw.ExpertKind == KindGGML && ggufBatchIndirectMoE {
				ok = true
				itemAt := make([]int, t.Experts)
				for i := range itemAt {
					itemAt[i] = -1
				}
				for ai, eid := range activeEids {
					itemAt[eid] = ai
				}
				for b := 0; b < B && ok; b++ {
					ids := tokIDs[b]
					k := len(ids)
					idxs := make([]int, k)
					se := make([]StreamedExpert, k)
					needStream := false
					for j, eid := range ids {
						idxs[j] = j
						ai := itemAt[eid]
						if ai < 0 {
							ok = false
							break
						}
						if items[ai].raw13 != nil {
							se[j] = StreamedExpert{
								W13RawBuf: items[ai].raw13, W13ScaleBuf: items[ai].sc13,
								W2RawBuf: items[ai].raw2, W2ScaleBuf: items[ai].sc2,
							}
							needStream = true
						}
					}
					if !ok {
						break
					}
					var streamedTok []StreamedExpert
					if needStream {
						streamedTok = se
					}
					if !metalRunMoEBatch(lw.Experts, streamedTok, idxs, ids, normeds[b], tokWts[b], moeOuts[b], t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap) {
						ok = false
					}
				}
				if !ok {
					for b := range moeOuts {
						clear(moeOuts[b])
					}
				}
			} else if lw.ExpertKind == KindGGML {
				itemAt := make([]int, t.Experts)
				for i := range itemAt {
					itemAt[i] = -1
				}
				for ai, eid := range activeEids {
					itemAt[eid] = ai
				}
				tokPos := make([][]int, B)
				for b := 0; b < B; b++ {
					ids := tokIDs[b]
					pos := make([]int, len(ids))
					for j, eid := range ids {
						pos[j] = itemAt[eid]
					}
					tokPos[b] = pos
				}
				ok = metalRunMoEGGUF(items, normeds, moeOuts, tokPos, tokWts, t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
			} else if lw.ExpertKind == KindNVFP4 {
				ok = metalRunMoENVFP4(items, normeds, moeOuts, nil, nil, t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
			} else {
				ok = metalRunMoEVerify(items, normeds, moeOuts, t.HiddenSize, t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
			}
		}
		if ok {
			gpuMoEDone = true
		} else {
			releaseStreamed(streamed)
			firstErr = nil
		}
	}

	if !gpuMoEDone {
		// Limit concurrent expert SSD reads + compute to avoid unbounded scratch RAM.
		sem := make(chan struct{}, 8)
		for ai, eid := range activeEids {
			wg.Add(1)
			go func(ai, eid int, refs []expRef) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()

				ep := lw.Experts[eid]
				nb := len(refs)
				xs := make([][]float32, nb)
				w13Outs := make([][]float32, nb)
				acts := make([][]float32, nb)
				eOuts := make([][]float32, nb)
				for i, rf := range refs {
					xs[i] = normeds[rf.tok]
					w13Outs[i] = make([]float32, w13Rows)
					acts[i] = make([]float32, t.IntermediateSize)
					eOuts[i] = make([]float32, t.HiddenSize)
				}

				var w13rb, w13sb, w2rb, w2sb *SharedBuf
				if ep.W13.IsPinned() {
					if err := ep.W13.LinearBatch(xs, w13Outs); err != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						mu.Unlock()
						return
					}
				} else {
					var err error
					w13rb, w13sb, err = ep.W13.ReadFull()
					if err != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						mu.Unlock()
						return
					}
					if ep.W13.kind == KindGGML {
						for i := 0; i < nb; i++ {
							ep.W13.MatVecData(w13rb.Bytes(), nil, xs[i], w13Outs[i])
						}
					} else {
						for i := 0; i < nb; i += 3 {
							var x2, o2, x3, o3 []float32
							if i+1 < nb {
								x2, o2 = xs[i+1], w13Outs[i+1]
							}
							if i+2 < nb {
								x3, o3 = xs[i+2], w13Outs[i+2]
							}
							packedMatTriple(int(ep.W13.kind), ep.W13.globalScale, w13rb.Bytes(), w13sb.Bytes(), ep.W13.cols, xs[i], w13Outs[i], x2, o2, x3, o3)
						}
					}
				}
				for i := 0; i < nb; i++ {
					situ(acts[i], w13Outs[i], t.IntermediateSize, t.MLPGateSoftcap, t.MLPUpSoftcap)
				}
				if ep.W2.IsPinned() {
					if err := ep.W2.LinearBatch(acts, eOuts); err != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						mu.Unlock()
						return
					}
				} else {
					var err error
					w2rb, w2sb, err = ep.W2.ReadFull()
					if err != nil {
						mu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						mu.Unlock()
						return
					}
					if ep.W2.kind == KindGGML {
						for i := 0; i < nb; i++ {
							ep.W2.MatVecData(w2rb.Bytes(), nil, acts[i], eOuts[i])
						}
					} else {
						for i := 0; i < nb; i += 3 {
							var x2, o2, x3, o3 []float32
							if i+1 < nb {
								x2, o2 = acts[i+1], eOuts[i+1]
							}
							if i+2 < nb {
								x3, o3 = acts[i+2], eOuts[i+2]
							}
							packedMatTriple(int(ep.W2.kind), ep.W2.globalScale, w2rb.Bytes(), w2sb.Bytes(), ep.W2.cols, acts[i], eOuts[i], x2, o2, x3, o3)
						}
					}
				}
				if w13rb != nil && w2rb != nil {
					streamed[ai] = StreamedExpert{ID: eid, W13RawBuf: w13rb, W13ScaleBuf: w13sb, W2RawBuf: w2rb, W2ScaleBuf: w2sb}
				}
				mu.Lock()
				for i, rf := range refs {
					out := moeOuts[rf.tok]
					eo := eOuts[i]
					wt := rf.wt
					for j, v := range eo {
						out[j] += wt * v
					}
				}
				mu.Unlock()
			}(ai, eid, groups[eid])
		}
		wg.Wait()
	}
	if isOuter {
		m.Prof.MoEOuter += time.Since(tM)
	} else {
		m.Prof.MoEPinned += time.Since(tM)
	}
	if firstErr != nil {
		return nil, firstErr
	}
	if m.expertCache != nil && isOuter && len(activeEids) > 0 {
		tC := time.Now()
		weight := 1.0
		if lw.ExpertKind == KindMXFP8 {
			weight = 2.0
		}
		var allIDs []int
		for _, eid := range activeEids {
			for range groups[eid] {
				allIDs = append(allIDs, eid)
			}
		}
		m.expertCache.RecordWithData(phys, allIDs, lw.Experts, streamed, weight)
		m.Prof.CacheRecord += time.Since(tC)
	} else if gpuMoEDone {
		releaseStreamed(streamed)
	}

	outs := make([][]float32, B)
	for b := 0; b < B; b++ {
		if B <= 8 {
			cache.MLPConv.RecordInput(b, moeOuts[b])
		}
		convOut := cache.MLPConv.Step(moeOuts[b], lw.MLPConvW, false, nil, t.SConvKernelSize, 1)
		out := make([]float32, t.HiddenSize)
		for i := range out {
			out[i] = ffnInps[b][i] + convOut[i]
		}
		outs[b] = out
	}
	return outs, nil
}

// gpuOrCPULinearBatch projects one token on the decode Metal matvec. A whole
// prefill chunk goes through LinearBatch: one command buffer per token is
// slower than the projection, especially for the router.
func gpuOrCPULinearBatch(m *Matrix, xs, outs [][]float32) error {
	if m == nil || len(xs) == 0 {
		return nil
	}
	if len(xs) > 1 {
		return m.LinearBatch(xs, outs)
	}
	if m.IsPinned() && (m.kind == KindF32 || m.kind == KindBF16 || m.kind == KindQ8_0) && metalRunMatrix(m, xs[0], outs[0]) {
		return nil
	}
	return m.LinearBatch(xs, outs)
}

func releaseStreamed(streamed []StreamedExpert) {
	for i := range streamed {
		putReadBuf(streamed[i].W13RawBuf)
		putReadBuf(streamed[i].W13ScaleBuf)
		putReadBuf(streamed[i].W2RawBuf)
		putReadBuf(streamed[i].W2ScaleBuf)
		streamed[i] = StreamedExpert{}
	}
}

type slotSnapshot struct {
	attnLen  int
	kConv    []float32
	vConv    []float32
	attnConv []float32
	mlpConv  []float32
	swaK     []uint16
	swaV     []uint16
}

type ModelSnapshot struct {
	pos      int
	maxBatch int
	slots    []slotSnapshot
}

func (m *Model) Snapshot(maxBatch int) ModelSnapshot {
	t := m.c.Text
	snap := ModelSnapshot{
		pos:      m.pos,
		maxBatch: maxBatch,
		slots:    make([]slotSnapshot, len(m.caches)),
	}
	copyFlat := func(cs *ConvState) []float32 {
		n := (cs.kSize - 1) * cs.ch
		flat := cs.histBuf.Float32Slice()[:n]
		out := make([]float32, n)
		copy(out, flat)
		return out
	}
	for i, lc := range m.caches {
		ac := lc.Attn
		ss := slotSnapshot{
			attnLen:  ac.Len,
			kConv:    copyFlat(ac.KConv),
			vConv:    copyFlat(ac.VConv),
			attnConv: copyFlat(ac.AttnConv),
			mlpConv:  copyFlat(lc.MLPConv),
		}
		if ac.IsSWA && m.pos+maxBatch > t.SlidingWindowSize {
			kvDim := ac.KVDim
			ss.swaK = make([]uint16, maxBatch*kvDim)
			ss.swaV = make([]uint16, maxBatch*kvDim)
			for b := 0; b < maxBatch; b++ {
				slot := (m.pos + b) % t.SlidingWindowSize
				copy(ss.swaK[b*kvDim:(b+1)*kvDim], ac.K[slot*kvDim:(slot+1)*kvDim])
				copy(ss.swaV[b*kvDim:(b+1)*kvDim], ac.V[slot*kvDim:(slot+1)*kvDim])
			}
		}
		snap.slots[i] = ss
	}
	return snap
}

func (m *Model) Rollback(snap ModelSnapshot, acceptLen int) {
	t := m.c.Text
	m.pos = snap.pos + acceptLen
	for i, lc := range m.caches {
		ac := lc.Attn
		ss := snap.slots[i]
		ac.Len = m.pos
		if len(ss.swaK) > 0 {
			kvDim := ac.KVDim
			for b := acceptLen; b < snap.maxBatch; b++ {
				slot := (snap.pos + b) % t.SlidingWindowSize
				copy(ac.K[slot*kvDim:(slot+1)*kvDim], ss.swaK[b*kvDim:(b+1)*kvDim])
				copy(ac.V[slot*kvDim:(slot+1)*kvDim], ss.swaV[b*kvDim:(b+1)*kvDim])
			}
		}
		ac.KConv.Rollback(ss.kConv, acceptLen)
		ac.VConv.Rollback(ss.vConv, acceptLen)
		ac.AttnConv.Rollback(ss.attnConv, acceptLen)
		lc.MLPConv.Rollback(ss.mlpConv, acceptLen)
	}
}

// VerifyBatch runs B tokens (e.g. [anchor, draft_0..draft_{B-2}]) through the target model
// in a single batched pass, returning logits[0..B-1] and captured MTP target states[0..B-1].
func (m *Model) VerifyBatch(tokens []int) ([][]float32, [][4][]float32, error) {
	B := len(tokens)
	if B == 0 {
		return nil, nil, fmt.Errorf("VerifyBatch: empty tokens")
	}
	t := m.c.Text
	startPos := m.pos
	curs := make([][]float32, B)
	taus := make([]float32, B)
	blockss := make([][][]float32, B)
	targets := make([][4][]float32, B)
	for b := 0; b < B; b++ {
		cur := make([]float32, t.HiddenSize)
		if err := m.embed.ReadRow(tokens[b], cur); err != nil {
			return nil, nil, err
		}
		rmsNorm(cur, cur, m.embedNorm, t.NormEps)
		curs[b] = cur
		ratio := float64(startPos+b+1) / float64(t.LogScalingNFloor)
		if ratio < 1.0 {
			ratio = 1.0
		}
		taus[b] = float32(1.0) + t.LogScalingAlpha*float32(math.Log(ratio))
	}

	l := t.Loop
	for il := 0; il < l.CoreStart; il++ {
		if il == 5 {
			for b := 0; b < B; b++ {
				targets[b][0] = append([]float32(nil), curs[b]...)
			}
		}
		var err error
		if curs, err = m.runLayerBatch(il, il, curs, blockss, nil, startPos, taus); err != nil {
			return nil, nil, err
		}
	}
	preludes := make([][]float32, B)
	preludeBlocks := make([][][]float32, B)
	for b := 0; b < B; b++ {
		preludes[b] = curs[b]
		preludeBlocks[b] = append([][]float32(nil), blockss[b]...)
	}
	for pass := 0; pass < l.NumPasses; pass++ {
		var banks [][][]float32
		var bankOuts [][]float32
		if pass > 0 {
			banks = make([][][]float32, B)
			bankOuts = make([][]float32, B)
			for b := 0; b < B; b++ {
				banks[b] = append([][]float32(nil), blockss[b][len(preludeBlocks[b])+1:]...)
				bankOuts[b] = curs[b]
				curs[b] = preludes[b]
				blockss[b] = append([][]float32(nil), preludeBlocks[b]...)
			}
		}
		for ip := l.CoreStart; ip < l.CoreEnd; ip++ {
			if pass == 1 && ip == l.CoreStart+5 {
				for b := 0; b < B; b++ {
					targets[b][1] = append([]float32(nil), curs[b]...)
				}
			}
			if pass == 2 && ip == l.CoreStart+11 {
				for b := 0; b < B; b++ {
					targets[b][2] = append([]float32(nil), curs[b]...)
				}
			}
			slot := ip
			if pass > 0 {
				slot = t.Layers + (pass-1)*(l.CoreEnd-l.CoreStart) + (ip - l.CoreStart)
			}
			var msgs [][][]float32
			if pass > 0 {
				msgs = make([][][]float32, B)
				for b := 0; b < B; b++ {
					msgs[b] = attnResMix(banks[b], bankOuts[b], m.layers[ip].MsgQueries[:], t.NormEps)
				}
			}
			var err error
			if curs, err = m.runLayerBatch(slot, ip, curs, blockss, msgs, startPos, taus); err != nil {
				return nil, nil, err
			}
		}
	}
	for il := l.CoreEnd; il < t.Layers; il++ {
		var err error
		if curs, err = m.runLayerBatch(il, il, curs, blockss, nil, startPos, taus); err != nil {
			return nil, nil, err
		}
	}
	m.pos += B

	finalHiddens := make([][]float32, B)
	vocabPadded, _ := m.unembed.Shape()
	logitsAll := make([][]float32, B)
	for b := 0; b < B; b++ {
		fh := attnResMix(blockss[b], curs[b], [][]float32{m.outputResQuery}, t.NormEps)[0]
		rmsNorm(fh, fh, m.norm, t.NormEps)
		finalHiddens[b] = fh
		targets[b][3] = append([]float32(nil), fh...)
		logitsAll[b] = make([]float32, vocabPadded)
	}
	if err := m.unembed.LinearBatch(finalHiddens, logitsAll); err != nil {
		return nil, nil, err
	}
	unpadded := t.UnpaddedVocabSize
	if unpadded <= 0 || unpadded > vocabPadded {
		unpadded = vocabPadded
	}
	for b := 0; b < B; b++ {
		logitsAll[b] = logitsAll[b][:unpadded]
		if capVal := t.FinalLogitSoftcapping; capVal > 0 {
			fastSoftcap(logitsAll[b], capVal)
		}
	}
	return logitsAll, targets, nil
}

// VerifyBatchGPU runs B tokens through the GPU-resident pipe (if available) and
// returns logits[0..B-1], falling back to VerifyBatch when GPU pipe is unavailable.
func (m *Model) VerifyBatchGPU(tokens []int) ([][]float32, error) {
	B := len(tokens)
	if B == 0 {
		return nil, fmt.Errorf("VerifyBatchGPU: empty tokens")
	}
	kind0 := m.layers[0].ExpertKind
	if m.gpuCore == nil || m.c.ModelType != "inkling2_loop" || (kind0 != KindGGML && kind0 != KindNVFP4) || B > 256 {
		logits, _, err := m.VerifyBatch(tokens)
		return logits, err
	}
	if B == 1 {
		l, err := m.Step(tokens[0])
		if err != nil {
			return nil, err
		}
		return [][]float32{l}, nil
	}
	t := m.c.Text
	startPos := m.pos
	curs := make([][]float32, B)
	taus := make([]float32, B)
	blockss := make([][][]float32, B)
	for b := 0; b < B; b++ {
		cur := make([]float32, t.HiddenSize)
		if err := m.embed.ReadRow(tokens[b], cur); err != nil {
			return nil, err
		}
		rmsNorm(cur, cur, m.embedNorm, t.NormEps)
		curs[b] = cur
		ratio := float64(startPos+b+1) / float64(t.LogScalingNFloor)
		if ratio < 1.0 {
			ratio = 1.0
		}
		taus[b] = float32(1.0) + t.LogScalingAlpha*float32(math.Log(ratio))
	}
	l := t.Loop
	if err := m.gpuPipeBegin(curs, blockss); err != nil {
		return nil, err
	}
	if !m.runGPUPipeOuterPass(0, l.CoreStart, B, startPos, taus) {
		for il := 0; il < l.CoreStart; il++ {
			if err := m.runGPUPipeLayer(true, 0, il, il, B, startPos, taus); err != nil {
				return nil, err
			}
		}
	}
	m.gpuPipeSavePrelude()
	for pass := 0; pass < l.NumPasses; pass++ {
		if pass > 0 {
			m.gpuPipeNextPass(true)
		}
		if !m.runGPUPipeCorePass(pass, B, startPos, taus) {
			for ip := l.CoreStart; ip < l.CoreEnd; ip++ {
				slot := ip
				if pass > 0 {
					slot = t.Layers + (pass-1)*(l.CoreEnd-l.CoreStart) + (ip - l.CoreStart)
				}
				if err := m.runGPUPipeLayer(false, pass, ip, slot, B, startPos, taus); err != nil {
					return nil, err
				}
			}
		}
	}
	if !m.runGPUPipeOuterPass(l.CoreEnd, t.Layers, B, startPos, taus) {
		for il := l.CoreEnd; il < t.Layers; il++ {
			if err := m.runGPUPipeLayer(true, 0, il, il, B, startPos, taus); err != nil {
				return nil, err
			}
		}
	}
	pipeCurs, allBlocks, err := m.gpuPipeEndAll(B)
	if err != nil {
		return nil, err
	}
	m.pos += B

	finalHiddens := make([][]float32, B)
	vocabPadded, _ := m.unembed.Shape()
	logitsAll := make([][]float32, B)
	for b := 0; b < B; b++ {
		fh := attnResMix(allBlocks[b], pipeCurs[b], [][]float32{m.outputResQuery}, t.NormEps)[0]
		rmsNorm(fh, fh, m.norm, t.NormEps)
		finalHiddens[b] = fh
		logitsAll[b] = make([]float32, vocabPadded)
	}
	if err := m.unembed.LinearBatch(finalHiddens, logitsAll); err != nil {
		return nil, err
	}
	unpadded := t.UnpaddedVocabSize
	if unpadded <= 0 || unpadded > vocabPadded {
		unpadded = vocabPadded
	}
	for b := 0; b < B; b++ {
		logitsAll[b] = logitsAll[b][:unpadded]
		if capVal := t.FinalLogitSoftcapping; capVal > 0 {
			fastSoftcap(logitsAll[b], capVal)
		}
	}
	return logitsAll, nil
}
