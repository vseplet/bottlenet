package inkling2

import (
	"fmt"
	"math"
	"time"

	"github.com/vseplet/bottlenet/internal/safetensors"
)

type AttentionWeights struct {
	IsSWA     bool
	Norm      []float32 // SWA: attn_norm.weight
	QNorm     []float32 // Global: q_input_norm.weight
	KNorm     []float32 // Global: k_input_norm.weight
	VNorm     []float32 // Global: v_input_norm.weight
	WQ        *Matrix
	WK        *Matrix
	WV        *Matrix
	WR        *Matrix
	WO        *Matrix
	GateAttn  *Matrix
	SinkProj  *Matrix
	QClip     []float32
	RelClip   []float32
	RelProj   []float32 // [d_rel, rel_extent] -> transposed/stored as [rel_extent * d_rel] for fast dot
	KConvW    []float32 // SWA: [kvDim*K], Global: static_w [K*kvDim]
	VConvW    []float32
	KConvProj *Matrix // Global only
	VConvProj *Matrix // Global only
	AttnConvW []float32

	// Packed fused matrices (built in PackPinned, zero extra RAM):
	QPacked *Matrix // SWA: WQ+Gate+WK+WV+WR+Sink; Global: WQ+Gate+WR+Sink
	KPacked *Matrix // Global: WK+KConvProj
	VPacked *Matrix // Global: WV+VConvProj
}

type AttentionCache struct {
	IsSWA     bool
	Window    int
	KVDim     int
	KVQ4Bytes int
	KConv     *ConvState
	VConv     *ConvState
	AttnConv  *ConvState
	K         []uint16 // SWA BF16 [slot * kvDim + d]
	V         []uint16 // SWA BF16 [slot * kvDim + d]
	KQ4       []byte   // Global Q4_0 [pos * kvQ4Bytes + ...]
	VQ4       []byte   // Global Q4_0 [pos * kvQ4Bytes + ...]
	// batchGPUAttn selects the float-Q Metal attention used by GGUF prefill chunks.
	batchGPUAttn bool
	kBuf         *SharedBuf
	vBuf         *SharedBuf
	kq4Buf       *SharedBuf
	vq4Buf       *SharedBuf
	Len          int

	// Reusable scratch buffers (zero per-token heap allocs)
	normQ, normK, normV []float32
	q, k, v, r, sinks   []float32
	gate, kDyn, vDyn    []float32
	packed, qOut, kOut  []float32
	vOut, attnOut, wo   []float32
}

func NewAttentionCache(isSWA bool, window, kvDim, convK, hidden int) *AttentionCache {
	c := &AttentionCache{
		IsSWA:    isSWA,
		Window:   window,
		KVDim:    kvDim,
		KConv:    NewConvState(convK, kvDim),
		VConv:    NewConvState(convK, kvDim),
		AttnConv: NewConvState(convK, hidden),
	}
	if !isSWA && kvDim%32 == 0 {
		c.KVQ4Bytes = (kvDim / 32) * 18
		c.kq4Buf = allocSharedBuf(256 * c.KVQ4Bytes)
		c.vq4Buf = allocSharedBuf(256 * c.KVQ4Bytes)
		c.KQ4 = c.kq4Buf.Bytes()
		c.VQ4 = c.vq4Buf.Bytes()
	} else {
		capSlots := 256
		if isSWA {
			capSlots = window
		}
		c.kBuf = allocSharedBuf(capSlots * kvDim * 2)
		c.vBuf = allocSharedBuf(capSlots * kvDim * 2)
		c.K = c.kBuf.Uint16Slice()
		c.V = c.vBuf.Uint16Slice()
	}
	return c
}

func (c *AttentionCache) Reset() {
	if c == nil {
		return
	}
	c.KConv.Reset()
	c.VConv.Reset()
	c.AttnConv.Reset()
	c.Len = 0
}

func (c *AttentionCache) EnsureQ4Cap(pos int) {
	if c.KVQ4Bytes <= 0 {
		return
	}
	need := (pos + 1) * c.KVQ4Bytes
	if len(c.KQ4) >= need {
		return
	}
	newCap := len(c.KQ4) * 2
	if newCap < need {
		newCap = need
	}
	nk := allocSharedBuf(newCap)
	nv := allocSharedBuf(newCap)
	copy(nk.Bytes(), c.KQ4)
	copy(nv.Bytes(), c.VQ4)
	freeSharedBuf(c.kq4Buf)
	freeSharedBuf(c.vq4Buf)
	c.kq4Buf, c.vq4Buf = nk, nv
	c.KQ4, c.VQ4 = nk.Bytes(), nv.Bytes()
}

func (c *AttentionCache) EnsureBF16Cap(pos int) {
	if c.IsSWA || c.KVQ4Bytes > 0 {
		return
	}
	need := (pos + 1) * c.KVDim
	if len(c.K) >= need {
		return
	}
	newCap := len(c.K) * 2
	if newCap < need {
		newCap = need
	}
	nk := allocSharedBuf(newCap * 2)
	nv := allocSharedBuf(newCap * 2)
	copy(nk.Uint16Slice(), c.K)
	copy(nv.Uint16Slice(), c.V)
	freeSharedBuf(c.kBuf)
	freeSharedBuf(c.vBuf)
	c.kBuf, c.vBuf = nk, nv
	c.K, c.V = nk.Uint16Slice(), nv.Uint16Slice()
}

func OpenAttentionWeights(store safetensors.Store, c *Config, phys int) (*AttentionWeights, error) {
	isSWA := c.IsLocalLayer(phys)
	p := fmt.Sprintf("model.llm.layers.%d.", phys)
	aw := &AttentionWeights{IsSWA: isSWA}
	var err error
	if isSWA {
		if aw.Norm, err = LoadVector(store, p+"attn_norm.weight"); err != nil {
			return nil, err
		}
		if aw.KConvW, err = LoadVector(store, p+"attn.k_sconv.weight"); err != nil {
			return nil, err
		}
		if aw.VConvW, err = LoadVector(store, p+"attn.v_sconv.weight"); err != nil {
			return nil, err
		}
	} else {
		if aw.QNorm, err = LoadVector(store, p+"q_input_norm.weight"); err != nil {
			return nil, err
		}
		if aw.KNorm, err = LoadVector(store, p+"k_input_norm.weight"); err != nil {
			return nil, err
		}
		if aw.VNorm, err = LoadVector(store, p+"v_input_norm.weight"); err != nil {
			return nil, err
		}
		if aw.KConvW, err = LoadVector(store, p+"attn.k_sconv.static_w"); err != nil {
			return nil, err
		}
		if aw.VConvW, err = LoadVector(store, p+"attn.v_sconv.static_w"); err != nil {
			return nil, err
		}
		if aw.KConvProj, err = OpenMatrix(store, p+"attn.k_sconv.weight_proj"); err != nil {
			return nil, err
		}
		if aw.VConvProj, err = OpenMatrix(store, p+"attn.v_sconv.weight_proj"); err != nil {
			return nil, err
		}
	}
	if aw.AttnConvW, err = LoadVector(store, p+"attn_sconv.weight"); err != nil {
		return nil, err
	}
	if aw.WQ, err = OpenMatrix(store, p+"attn.wq_du.weight"); err != nil {
		return nil, err
	}
	if aw.WK, err = OpenMatrix(store, p+"attn.wk_dv.weight"); err != nil {
		return nil, err
	}
	if aw.WV, err = OpenMatrix(store, p+"attn.wv_dv.weight"); err != nil {
		return nil, err
	}
	if aw.WR, err = OpenMatrix(store, p+"attn.wr_du.weight"); err != nil {
		return nil, err
	}
	if aw.WO, err = OpenMatrix(store, p+"attn.wo_ud.weight"); err != nil {
		return nil, err
	}
	if aw.GateAttn, err = OpenMatrix(store, p+"attn.gate_attn.weight"); err != nil {
		return nil, err
	}
	if aw.SinkProj, err = OpenMatrix(store, p+"attn.attn_sink_proj.weight"); err != nil {
		return nil, err
	}
	if aw.QClip, err = LoadVector(store, p+"attn.q_l2_clip.scale"); err != nil {
		return nil, err
	}
	if aw.RelClip, err = LoadVector(store, p+"attn.rel_l2_clip.scale"); err != nil {
		return nil, err
	}
	rawProj, err := LoadVector(store, p+"attn.rel_logits_proj.proj")
	if err != nil {
		return nil, err
	}
	// Transpose [d_rel, ext] -> [ext, d_rel] for contiguous dot products.
	dRel := c.Text.DRel
	relExt := c.Text.RelExtent
	if isSWA {
		relExt = c.Text.SlidingWindowSize
	}
	if len(rawProj) != dRel*relExt {
		return nil, fmt.Errorf("rel_logits_proj shape mismatch: got %d, want %d", len(rawProj), dRel*relExt)
	}
	aw.RelProj = make([]float32, len(rawProj))
	for r := 0; r < dRel; r++ {
		for d := 0; d < relExt; d++ {
			aw.RelProj[d*dRel+r] = rawProj[r*relExt+d]
		}
	}
	return aw, nil
}

func (aw *AttentionWeights) Matrices() []*Matrix {
	ms := []*Matrix{aw.WQ, aw.WK, aw.WV, aw.WR, aw.WO, aw.GateAttn, aw.SinkProj}
	if aw.KConvProj != nil {
		ms = append(ms, aw.KConvProj, aw.VConvProj)
	}
	return ms
}

// PackPinned merges pinned Q/K/V/R/Gate/Sink matrices that share an input vector
// into contiguous SharedBuf matrices (zero extra RAM) to cut Metal launch overhead.
func (aw *AttentionWeights) PackPinned() {
	concat := func(ms ...*Matrix) *Matrix {
		totalRows := 0
		totalBytes := 0
		cols := ms[0].cols
		kind := ms[0].kind
		for _, m := range ms {
			if !m.IsPinned() || m.kind != kind || m.cols != cols {
				return nil
			}
			totalRows += m.rows
			totalBytes += len(m.pinned)
		}
		buf := allocSharedBuf(totalBytes)
		dst := buf.Bytes()
		off := 0
		for _, m := range ms {
			copy(dst[off:], m.pinned)
			off += len(m.pinned)
			m.Unpin()
		}
		return &Matrix{
			kind:        kind,
			rows:        totalRows,
			cols:        cols,
			rowBytes:    ms[0].rowBytes,
			globalScale: 1.0,
			pinned:      dst,
			rawBuf:      buf,
		}
	}
	if aw.IsSWA {
		aw.QPacked = concat(aw.WQ, aw.GateAttn, aw.WR, aw.SinkProj)
		aw.KPacked = aw.WK
		aw.VPacked = aw.WV
		aw.QPacked.QuantizeQ8()
		aw.KPacked.QuantizeQ8()
		aw.VPacked.QuantizeQ8()
	} else {
		aw.QPacked = concat(aw.WQ, aw.GateAttn, aw.WR, aw.SinkProj)
		aw.KPacked = concat(aw.WK, aw.KConvProj)
		aw.VPacked = concat(aw.WV, aw.VConvProj)
		aw.QPacked.QuantizeQ8()
		aw.KPacked.QuantizeQ8()
		aw.VPacked.QuantizeQ8()
	}
	aw.WO.QuantizeQ8()
}

func encodeBF16(src []float32) []uint16 {
	dst := make([]uint16, len(src))
	for i, v := range src {
		b := math.Float32bits(v)
		dst[i] = uint16((b + 0x7fff + ((b >> 16) & 1)) >> 16)
	}
	return dst
}

func allocF32(buf *[]float32, n int) []float32 {
	if cap(*buf) < n {
		*buf = make([]float32, n)
	}
	return (*buf)[:n]
}

func (aw *AttentionWeights) ForwardStep(c *Config, cache *AttentionCache, inQ, inK, inV []float32, pos int, tau float32, prof *Profile) ([]float32, error) {
	t := c.Text
	// 1. Input normalization
	normQ := allocF32(&cache.normQ, len(inQ))
	var normK, normV []float32
	if aw.IsSWA {
		rmsNorm(normQ, inQ, aw.Norm, t.NormEps)
		if &inK[0] == &inQ[0] {
			normK = normQ
		} else {
			normK = allocF32(&cache.normK, len(inK))
			rmsNorm(normK, inK, aw.Norm, t.NormEps)
		}
		if &inV[0] == &inQ[0] {
			normV = normQ
		} else {
			normV = allocF32(&cache.normV, len(inV))
			rmsNorm(normV, inV, aw.Norm, t.NormEps)
		}
	} else {
		rmsNorm(normQ, inQ, aw.QNorm, t.NormEps)
		normK = allocF32(&cache.normK, len(inK))
		rmsNorm(normK, inK, aw.KNorm, t.NormEps)
		normV = allocF32(&cache.normV, len(inV))
		rmsNorm(normV, inV, aw.VNorm, t.NormEps)
	}

	// 2. Projections (single work-stealing pass when all matrices are pinned)
	q := allocF32(&cache.q, t.Heads*t.HeadDim)
	k := allocF32(&cache.k, t.KVHeads*t.HeadDim)
	v := allocF32(&cache.v, t.KVHeads*t.HeadDim)
	r := allocF32(&cache.r, t.Heads*t.DRel)
	sinks := allocF32(&cache.sinks, t.Heads)
	gate := allocF32(&cache.gate, t.Heads*t.HeadDim)

	var kDyn, vDyn []float32
	if !aw.IsSWA {
		kDyn = allocF32(&cache.kDyn, t.KVHeads*t.SConvKernelSize)
		vDyn = allocF32(&cache.vDyn, t.KVHeads*t.SConvKernelSize)
	}

	tQ := time.Now()
	if aw.QPacked != nil && aw.KPacked != nil && aw.VPacked != nil {
		qOut := allocF32(&cache.qOut, aw.QPacked.rows)
		kOut := allocF32(&cache.kOut, aw.KPacked.rows)
		vOut := allocF32(&cache.vOut, aw.VPacked.rows)
		runPinnedBatch([]matBatchJob{
			{m: aw.QPacked, x: normQ, out: qOut},
			{m: aw.KPacked, x: normK, out: kOut},
			{m: aw.VPacked, x: normV, out: vOut},
		})
		o := 0
		copy(q, qOut[o:o+len(q)])
		o += len(q)
		copy(gate, qOut[o:o+len(gate)])
		o += len(gate)
		copy(r, qOut[o:o+len(r)])
		o += len(r)
		copy(sinks, qOut[o:o+len(sinks)])
		copy(k, kOut[:len(k)])
		copy(v, vOut[:len(v)])
		if !aw.IsSWA {
			copy(kDyn, kOut[len(k):])
			copy(vDyn, vOut[len(v):])
		}
	} else {
		type projTask struct {
			m   *Matrix
			in  []float32
			out []float32
		}
		tasks := []projTask{
			{aw.WQ, normQ, q},
			{aw.GateAttn, normQ, gate},
			{aw.WK, normK, k},
			{aw.WV, normV, v},
			{aw.WR, normQ, r},
			{aw.SinkProj, normQ, sinks},
		}
		if !aw.IsSWA {
			tasks = append(tasks, projTask{aw.KConvProj, normK, kDyn}, projTask{aw.VConvProj, normV, vDyn})
		}

		allPinned := true
		for _, tk := range tasks {
			if !tk.m.IsPinned() {
				allPinned = false
				break
			}
		}
		if allPinned {
			jobs := make([]matBatchJob, len(tasks))
			for i, tk := range tasks {
				jobs[i] = matBatchJob{m: tk.m, x: tk.in, out: tk.out}
			}
			runPinnedBatch(jobs)
		} else {
			for _, tk := range tasks {
				if err := tk.m.MatVec(tk.in, tk.out); err != nil {
					return nil, err
				}
			}
		}
	}
	if prof != nil {
		prof.AttnQKV += time.Since(tQ)
	}

	k = cache.KConv.StepReuse(k, aw.KConvW, !aw.IsSWA, kDyn, t.SConvKernelSize, t.KVHeads)
	v = cache.VConv.StepReuse(v, aw.VConvW, !aw.IsSWA, vDyn, t.SConvKernelSize, t.KVHeads)

	// 3. L2 clip + V norm + tau scaling
	l2Clip(q, aw.QClip, t.Heads, t.HeadDim, t.QKL2ClipThreshold)
	l2Clip(k, nil, t.KVHeads, t.HeadDim, t.QKL2ClipThreshold)
	for h := 0; h < t.KVHeads; h++ {
		sl := v[h*t.HeadDim : (h+1)*t.HeadDim]
		rmsNorm(sl, sl, nil, t.NormEps)
	}
	l2Clip(r, aw.RelClip, t.Heads, t.DRel, t.RelL2ClipThreshold)
	if !aw.IsSWA && tau != 1.0 {
		for i := range q {
			q[i] *= tau
		}
		for i := range r {
			r[i] *= tau
		}
	}

	// 4. Store K, V into cache (BF16 for SWA 1024 ring, Q4_0 for Global 250k+ context)
	kvDim := cache.KVDim
	if cache.KVQ4Bytes > 0 {
		cache.EnsureQ4Cap(pos)
		off := pos * cache.KVQ4Bytes
		q4EncodeF32(k, cache.KQ4[off:off+cache.KVQ4Bytes])
		q4EncodeF32(v, cache.VQ4[off:off+cache.KVQ4Bytes])
	} else if aw.IsSWA {
		slot := pos % t.SlidingWindowSize
		off := slot * kvDim
		for i, val := range k {
			b := math.Float32bits(val)
			cache.K[off+i] = uint16((b + 0x7fff + ((b >> 16) & 1)) >> 16)
		}
		for i, val := range v {
			b := math.Float32bits(val)
			cache.V[off+i] = uint16((b + 0x7fff + ((b >> 16) & 1)) >> 16)
		}
	} else {
		cache.EnsureBF16Cap(pos)
		off := pos * kvDim
		for i, val := range k {
			b := math.Float32bits(val)
			cache.K[off+i] = uint16((b + 0x7fff + ((b >> 16) & 1)) >> 16)
		}
		for i, val := range v {
			b := math.Float32bits(val)
			cache.V[off+i] = uint16((b + 0x7fff + ((b >> 16) & 1)) >> 16)
		}
	}
	cache.Len = pos + 1

	// 5. Compute attention over valid window/full context via NEON + GCD
	startPos := 0
	if aw.IsSWA && pos+1 > t.SlidingWindowSize {
		startPos = pos + 1 - t.SlidingWindowSize
	}
	attnOut := allocF32(&cache.attnOut, t.Heads*t.HeadDim)
	invSqrtD := float32(1.0 / math.Sqrt(float64(t.HeadDim)))
	tC := time.Now()
	if cache.KVQ4Bytes > 0 {
		q4AttnStep(q, r, sinks, aw.RelProj, t.DRel, cache.KQ4, cache.VQ4, attnOut,
			t.Heads, t.KVHeads, t.HeadDim, pos, startPos, invSqrtD)
	} else {
		bf16AttnStep(q, r, sinks, aw.RelProj, t.DRel, cache.K, cache.V, attnOut,
			t.Heads, t.KVHeads, t.HeadDim, aw.IsSWA, t.SlidingWindowSize, pos, startPos, invSqrtD)
	}
	if prof != nil {
		prof.AttnCPU += time.Since(tC)
	}

	// 6. Output gate + WO + post-attn sconv
	for i := range attnOut {
		attnOut[i] *= sigmoid(gate[i])
	}
	woOut := allocF32(&cache.wo, t.HiddenSize)
	tW := time.Now()
	if err := aw.WO.MatVec(attnOut, woOut); err != nil {
		return nil, err
	}
	if prof != nil {
		prof.AttnWO += time.Since(tW)
	}
	return cache.AttnConv.StepReuse(woOut, aw.AttnConvW, false, nil, t.SConvKernelSize, 1), nil
}

// ForwardBatch processes B causal tokens [startPos .. startPos+B-1] while reading
// Q/K/V/R/Gate/Sink and WO weight matrices only ONCE per batch.
func (aw *AttentionWeights) ForwardBatch(c *Config, cache *AttentionCache, inQs, inKs, inVs [][]float32, startPos int, taus []float32) ([][]float32, error) {
	B := len(inQs)
	if B == 0 {
		return nil, nil
	}
	if B == 1 {
		out, err := aw.ForwardStep(c, cache, inQs[0], inKs[0], inVs[0], startPos, taus[0], nil)
		if err != nil {
			return nil, err
		}
		return [][]float32{out}, nil
	}
	t := c.Text
	normQs := make([][]float32, B)
	normKs := make([][]float32, B)
	normVs := make([][]float32, B)
	for b := 0; b < B; b++ {
		normQs[b] = make([]float32, len(inQs[b]))
		if aw.IsSWA {
			rmsNorm(normQs[b], inQs[b], aw.Norm, t.NormEps)
			if &inKs[b][0] == &inQs[b][0] {
				normKs[b] = normQs[b]
			} else {
				normKs[b] = make([]float32, len(inKs[b]))
				rmsNorm(normKs[b], inKs[b], aw.Norm, t.NormEps)
			}
			if &inVs[b][0] == &inQs[b][0] {
				normVs[b] = normQs[b]
			} else {
				normVs[b] = make([]float32, len(inVs[b]))
				rmsNorm(normVs[b], inVs[b], aw.Norm, t.NormEps)
			}
		} else {
			rmsNorm(normQs[b], inQs[b], aw.QNorm, t.NormEps)
			normKs[b] = make([]float32, len(inKs[b]))
			rmsNorm(normKs[b], inKs[b], aw.KNorm, t.NormEps)
			normVs[b] = make([]float32, len(inVs[b]))
			rmsNorm(normVs[b], inVs[b], aw.VNorm, t.NormEps)
		}
	}

	qs := make([][]float32, B)
	ks := make([][]float32, B)
	vs := make([][]float32, B)
	rs := make([][]float32, B)
	sinkss := make([][]float32, B)
	gates := make([][]float32, B)
	var kDyns, vDyns [][]float32
	if !aw.IsSWA {
		kDyns = make([][]float32, B)
		vDyns = make([][]float32, B)
	}
	for b := 0; b < B; b++ {
		qs[b] = make([]float32, t.Heads*t.HeadDim)
		ks[b] = make([]float32, t.KVHeads*t.HeadDim)
		vs[b] = make([]float32, t.KVHeads*t.HeadDim)
		rs[b] = make([]float32, t.Heads*t.DRel)
		sinkss[b] = make([]float32, t.Heads)
		gates[b] = make([]float32, t.Heads*t.HeadDim)
		if !aw.IsSWA {
			kDyns[b] = make([]float32, t.KVHeads*t.SConvKernelSize)
			vDyns[b] = make([]float32, t.KVHeads*t.SConvKernelSize)
		}
	}

	lin := func(m *Matrix, xs, outs [][]float32) error {
		if cache.batchGPUAttn {
			return gpuOrCPULinearBatch(m, xs, outs)
		}
		return m.LinearBatch(xs, outs)
	}
	if aw.QPacked != nil && aw.KPacked != nil && aw.VPacked != nil {
		qOuts := make([][]float32, B)
		kOuts := make([][]float32, B)
		vOuts := make([][]float32, B)
		for b := 0; b < B; b++ {
			qOuts[b] = make([]float32, aw.QPacked.rows)
			kOuts[b] = make([]float32, aw.KPacked.rows)
			vOuts[b] = make([]float32, aw.VPacked.rows)
		}
		if err := lin(aw.QPacked, normQs, qOuts); err != nil {
			return nil, err
		}
		if err := lin(aw.KPacked, normKs, kOuts); err != nil {
			return nil, err
		}
		if err := lin(aw.VPacked, normVs, vOuts); err != nil {
			return nil, err
		}
		for b := 0; b < B; b++ {
			o := 0
			qp := qOuts[b]
			copy(qs[b], qp[o:o+len(qs[b])])
			o += len(qs[b])
			copy(gates[b], qp[o:o+len(gates[b])])
			o += len(gates[b])
			copy(rs[b], qp[o:o+len(rs[b])])
			o += len(rs[b])
			copy(sinkss[b], qp[o:o+len(sinkss[b])])
			copy(ks[b], kOuts[b][:len(ks[b])])
			copy(vs[b], vOuts[b][:len(vs[b])])
			if !aw.IsSWA {
				copy(kDyns[b], kOuts[b][len(ks[b]):])
				copy(vDyns[b], vOuts[b][len(vs[b]):])
			}
		}
	} else {
		if err := lin(aw.WQ, normQs, qs); err != nil {
			return nil, err
		}
		if err := lin(aw.GateAttn, normQs, gates); err != nil {
			return nil, err
		}
		if err := lin(aw.WK, normKs, ks); err != nil {
			return nil, err
		}
		if err := lin(aw.WV, normVs, vs); err != nil {
			return nil, err
		}
		if err := lin(aw.WR, normQs, rs); err != nil {
			return nil, err
		}
		if err := lin(aw.SinkProj, normQs, sinkss); err != nil {
			return nil, err
		}
		if !aw.IsSWA {
			if err := lin(aw.KConvProj, normKs, kDyns); err != nil {
				return nil, err
			}
			if err := lin(aw.VConvProj, normVs, vDyns); err != nil {
				return nil, err
			}
		}
	}

	attnOuts := make([][]float32, B)
	invSqrtD := float32(1.0 / math.Sqrt(float64(t.HeadDim)))
	kvDim := cache.KVDim
	for b := 0; b < B; b++ {
		pos := startPos + b
		var kDyn, vDyn []float32
		if !aw.IsSWA {
			kDyn, vDyn = kDyns[b], vDyns[b]
		}
		if B <= 8 {
			cache.KConv.RecordInput(b, ks[b])
			cache.VConv.RecordInput(b, vs[b])
		}
		k := cache.KConv.Step(ks[b], aw.KConvW, !aw.IsSWA, kDyn, t.SConvKernelSize, t.KVHeads)
		v := cache.VConv.Step(vs[b], aw.VConvW, !aw.IsSWA, vDyn, t.SConvKernelSize, t.KVHeads)
		q, r, tau := qs[b], rs[b], taus[b]
		l2Clip(q, aw.QClip, t.Heads, t.HeadDim, t.QKL2ClipThreshold)
		l2Clip(k, nil, t.KVHeads, t.HeadDim, t.QKL2ClipThreshold)
		for h := 0; h < t.KVHeads; h++ {
			sl := v[h*t.HeadDim : (h+1)*t.HeadDim]
			rmsNorm(sl, sl, nil, t.NormEps)
		}
		l2Clip(r, aw.RelClip, t.Heads, t.DRel, t.RelL2ClipThreshold)
		if !aw.IsSWA && tau != 1.0 {
			for i := range q {
				q[i] *= tau
			}
			for i := range r {
				r[i] *= tau
			}
		}
		if cache.KVQ4Bytes > 0 {
			cache.EnsureQ4Cap(pos)
			off := pos * cache.KVQ4Bytes
			q4EncodeF32(k, cache.KQ4[off:off+cache.KVQ4Bytes])
			q4EncodeF32(v, cache.VQ4[off:off+cache.KVQ4Bytes])
		} else if aw.IsSWA {
			slot := pos % t.SlidingWindowSize
			off := slot * kvDim
			for i, val := range k {
				bits := math.Float32bits(val)
				cache.K[off+i] = uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
			}
			for i, val := range v {
				bits := math.Float32bits(val)
				cache.V[off+i] = uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
			}
		} else {
			cache.EnsureBF16Cap(pos)
			off := pos * kvDim
			for i, val := range k {
				bits := math.Float32bits(val)
				cache.K[off+i] = uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
			}
			for i, val := range v {
				bits := math.Float32bits(val)
				cache.V[off+i] = uint16((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
			}
		}
		cache.Len = pos + 1
	}

	gpuAttn := false
	if cache.batchGPUAttn && t.HeadDim == 128 {
		var kBuf, vBuf *SharedBuf
		isQ4 := cache.KVQ4Bytes > 0
		if isQ4 {
			kBuf, vBuf = cache.kq4Buf, cache.vq4Buf
		} else {
			kBuf, vBuf = cache.kBuf, cache.vBuf
		}
		for b := 0; b < B; b++ {
			attnOuts[b] = make([]float32, t.Heads*t.HeadDim)
		}
		gpuAttn = metalRunAttnBatch(qs, rs, sinkss, gates, aw.RelProj, t.DRel,
			kBuf, vBuf, isQ4, attnOuts,
			t.Heads, t.KVHeads, t.HeadDim, aw.IsSWA, t.SlidingWindowSize, startPos, invSqrtD)
	}
	if !gpuAttn {
		for b := 0; b < B; b++ {
			pos := startPos + b
			sPos := 0
			if aw.IsSWA && pos+1 > t.SlidingWindowSize {
				sPos = pos + 1 - t.SlidingWindowSize
			}
			q, r, sinks, gate := qs[b], rs[b], sinkss[b], gates[b]
			ao := make([]float32, t.Heads*t.HeadDim)
			if cache.KVQ4Bytes > 0 {
				q4AttnStep(q, r, sinks, aw.RelProj, t.DRel, cache.KQ4, cache.VQ4, ao,
					t.Heads, t.KVHeads, t.HeadDim, pos, sPos, invSqrtD)
			} else {
				bf16AttnStep(q, r, sinks, aw.RelProj, t.DRel, cache.K, cache.V, ao,
					t.Heads, t.KVHeads, t.HeadDim, aw.IsSWA, t.SlidingWindowSize, pos, sPos, invSqrtD)
			}
			for i := range ao {
				ao[i] *= sigmoid(gate[i])
			}
			attnOuts[b] = ao
		}
	}

	woOuts := make([][]float32, B)
	for b := 0; b < B; b++ {
		woOuts[b] = make([]float32, t.HiddenSize)
	}
	if err := lin(aw.WO, attnOuts, woOuts); err != nil {
		return nil, err
	}
	outs := make([][]float32, B)
	for b := 0; b < B; b++ {
		if B <= 8 {
			cache.AttnConv.RecordInput(b, woOuts[b])
		}
		outs[b] = cache.AttnConv.Step(woOuts[b], aw.AttnConvW, false, nil, t.SConvKernelSize, 1)
	}
	return outs, nil
}
