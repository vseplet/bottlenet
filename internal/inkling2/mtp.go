package inkling2

import (
	"fmt"
	"math"

	"github.com/vseplet/bottlenet/internal/safetensors"
)

type MTPConfig struct {
	HiddenSize        int     `json:"hidden_size"`
	Layers            int     `json:"num_hidden_layers"`
	Heads             int     `json:"num_attention_heads"`
	KVHeads           int     `json:"num_key_value_heads"`
	HeadDim           int     `json:"head_dim"`
	IntermediateSize  int     `json:"intermediate_size"`
	NormEps           float64 `json:"rms_norm_eps"`
	RopeTheta         float64 `json:"rope_theta"`
	LocalLayerIDs     []int   `json:"local_layer_ids"`
	SlidingWindowSize int     `json:"sliding_window_size"`
	BlockSize         int     `json:"block_size"`
	MarkovRank        int     `json:"markov_rank"`
	TargetLayerIDs    []int   `json:"target_layer_ids"`
}

type MTPLayer struct {
	InputNorm    []float32
	PostAttnNorm []float32
	DFlareNorm   []float32
	QNorm        []float32
	KNorm        []float32
	KNormCtx     []float32
	QKVProj      *Matrix // [q_dim + 2*kv_dim, hidden]
	KVCtxProj    *Matrix // [2*kv_dim, hidden]
	OProj        *Matrix // [hidden, q_dim]
	GateUpProj   *Matrix // [2*inter, hidden]
	DownProj     *Matrix // [hidden, inter]
	IsLocal      bool
}

type MTPHead struct {
	DFlareNorm []float32
	MarkovW1   *Matrix   // [vocab, rank]
	RNNProjW   *Matrix   // [3*rank, 2*rank + 2*hidden]
	RNNProjB   []float32 // [3*rank]
	HiddenOutW *Matrix   // [hidden, rank]
	HiddenOutB []float32 // [hidden]
}

type MTPModel struct {
	cfg        MTPConfig
	textCfg    TextConfig
	embed      *Matrix
	embedNorm  []float32
	unembed    *Matrix
	fuseAlpha  [][]float32 // [layers+1][len(TargetLayerIDs)]
	maskEmbed  []float32
	norm       []float32
	layers     []MTPLayer
	head       MTPHead
	kvK        [][]float32 // [layers][cap * kv_dim]
	kvV        [][]float32 // [layers][cap * kv_dim]
	kvLen      int
	cosTable   []float32 // precomputed or computed on the fly per pos
	invFreq    []float64
	scrTargets [4][]float32
}

func OpenMTP(path string, target *Model) (*MTPModel, error) {
	return OpenMTPWithConfig(path, target.c.MTP, target)
}

func OpenMTPWithConfig(path string, mtpCfg *MTPConfig, target *Model) (*MTPModel, error) {
	if mtpCfg == nil {
		return nil, fmt.Errorf("config has no mtp_config")
	}
	st, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	defer st.Close()

	mc := *mtpCfg
	if mc.NormEps == 0 {
		mc.NormEps = target.c.Text.NormEps
	}
	if mc.RopeTheta == 0 {
		mc.RopeTheta = 1000000.0
	}
	if mc.BlockSize <= 0 {
		mc.BlockSize = 8
	}

	m := &MTPModel{
		cfg:       mc,
		textCfg:   target.c.Text,
		embed:     target.embed,
		embedNorm: target.embedNorm,
		unembed:   target.unembed,
		layers:    make([]MTPLayer, mc.Layers),
		kvK:       make([][]float32, mc.Layers),
		kvV:       make([][]float32, mc.Layers),
	}

	// Precompute RoPE inverse frequencies (NeoX style: half = head_dim / 2).
	half := mc.HeadDim / 2
	m.invFreq = make([]float64, half)
	for i := 0; i < half; i++ {
		m.invFreq[i] = 1.0 / math.Pow(mc.RopeTheta, float64(2*i)/float64(mc.HeadDim))
	}

	fuseRaw, err := LoadVector(st, "fuse_weight")
	if err != nil {
		return nil, err
	}
	nFeat := len(mc.TargetLayerIDs)
	nStages := mc.Layers + 1
	if len(fuseRaw) != nStages*nFeat {
		return nil, fmt.Errorf("fuse_weight len=%d, want %d", len(fuseRaw), nStages*nFeat)
	}
	m.fuseAlpha = make([][]float32, nStages)
	for s := 0; s < nStages; s++ {
		row := fuseRaw[s*nFeat : (s+1)*nFeat]
		mx := float32(-1e30)
		for _, v := range row {
			if v > mx {
				mx = v
			}
		}
		alpha := make([]float32, nFeat)
		var sum float32
		for j, v := range row {
			e := float32(math.Exp(float64(v - mx)))
			alpha[j] = e
			sum += e
		}
		for j := range alpha {
			alpha[j] /= sum
		}
		m.fuseAlpha[s] = alpha
	}

	if m.maskEmbed, err = LoadVector(st, "mask_embed"); err != nil {
		return nil, err
	}
	if m.norm, err = LoadVector(st, "norm.weight"); err != nil {
		return nil, err
	}

	pinQ8 := func(mat *Matrix) error {
		if err := mat.Pin(); err != nil {
			return err
		}
		mat.QuantizeQ8()
		return nil
	}
	concatAndPinQ8 := func(names ...string) (*Matrix, error) {
		ms := make([]*Matrix, len(names))
		totalRows := 0
		totalBytes := 0
		for i, nm := range names {
			mat, err := OpenMatrix(st, nm)
			if err != nil {
				return nil, err
			}
			if err := mat.Pin(); err != nil {
				return nil, err
			}
			ms[i] = mat
			totalRows += mat.rows
			totalBytes += len(mat.pinned)
		}
		buf := allocSharedBuf(totalBytes)
		dst := buf.Bytes()
		off := 0
		for _, mat := range ms {
			copy(dst[off:], mat.pinned)
			off += len(mat.pinned)
			mat.Unpin()
		}
		out := &Matrix{
			kind:        ms[0].kind,
			rows:        totalRows,
			cols:        ms[0].cols,
			rowBytes:    ms[0].rowBytes,
			globalScale: 1.0,
			pinned:      dst,
			rawBuf:      buf,
		}
		out.QuantizeQ8()
		return out, nil
	}

	localSet := make(map[int]bool)
	for _, id := range mc.LocalLayerIDs {
		localSet[id] = true
	}

	for l := 0; l < mc.Layers; l++ {
		p := fmt.Sprintf("layers.%d.", l)
		ly := MTPLayer{IsLocal: localSet[l]}
		if ly.InputNorm, err = LoadVector(st, p+"input_layernorm.weight"); err != nil {
			return nil, err
		}
		if ly.PostAttnNorm, err = LoadVector(st, p+"post_attention_layernorm.weight"); err != nil {
			return nil, err
		}
		if ly.DFlareNorm, err = LoadVector(st, p+"dflare_norm.weight"); err != nil {
			return nil, err
		}
		if ly.QNorm, err = LoadVector(st, p+"self_attn.q_norm.weight"); err != nil {
			return nil, err
		}
		if ly.KNorm, err = LoadVector(st, p+"self_attn.k_norm.weight"); err != nil {
			return nil, err
		}
		if ly.KNormCtx, err = LoadVector(st, p+"self_attn.k_norm_ctx.weight"); err != nil {
			return nil, err
		}
		if ly.QKVProj, err = concatAndPinQ8(p+"self_attn.q_proj.weight", p+"self_attn.k_proj.weight", p+"self_attn.v_proj.weight"); err != nil {
			return nil, err
		}
		if ly.KVCtxProj, err = concatAndPinQ8(p+"self_attn.k_proj_ctx.weight", p+"self_attn.v_proj_ctx.weight"); err != nil {
			return nil, err
		}
		if ly.OProj, err = OpenMatrix(st, p+"self_attn.o_proj.weight"); err != nil {
			return nil, err
		}
		if err := pinQ8(ly.OProj); err != nil {
			return nil, err
		}
		if ly.GateUpProj, err = concatAndPinQ8(p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight"); err != nil {
			return nil, err
		}
		if ly.DownProj, err = OpenMatrix(st, p+"mlp.down_proj.weight"); err != nil {
			return nil, err
		}
		if err := pinQ8(ly.DownProj); err != nil {
			return nil, err
		}
		m.layers[l] = ly
	}

	if m.head.DFlareNorm, err = LoadVector(st, "markov_head.dflare_norm.weight"); err != nil {
		return nil, err
	}
	if m.head.MarkovW1, err = OpenMatrix(st, "markov_head.markov_w1.weight"); err != nil {
		return nil, err
	}
	if err := m.head.MarkovW1.Pin(); err != nil {
		return nil, err
	}
	if m.head.RNNProjW, err = OpenMatrix(st, "markov_head.rnn_proj.weight"); err != nil {
		return nil, err
	}
	if err := m.head.RNNProjW.Pin(); err != nil {
		return nil, err
	}
	if m.head.RNNProjB, err = LoadVector(st, "markov_head.rnn_proj.bias"); err != nil {
		return nil, err
	}
	if m.head.HiddenOutW, err = OpenMatrix(st, "markov_head.hidden_out.weight"); err != nil {
		return nil, err
	}
	if err := m.head.HiddenOutW.Pin(); err != nil {
		return nil, err
	}
	if m.head.HiddenOutB, err = LoadVector(st, "markov_head.hidden_out.bias"); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *MTPModel) applyRoPE(x []float32, nHeads, pos int) {
	hd := m.cfg.HeadDim
	half := hd / 2
	for h := 0; h < nHeads; h++ {
		xh := x[h*hd : (h+1)*hd]
		for i := 0; i < half; i++ {
			ang := float64(pos) * m.invFreq[i]
			c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
			x0, x1 := xh[i], xh[i+half]
			xh[i] = x0*c - x1*s
			xh[i+half] = x0*s + x1*c
		}
	}
}

func (m *MTPModel) mixContext(targets [4][]float32, stage int) []float32 {
	dim := m.cfg.HiddenSize
	mixed := make([]float32, dim)
	alpha := m.fuseAlpha[stage]
	for j, a := range alpha {
		t := targets[j]
		for d := 0; d < dim; d++ {
			mixed[d] += a * t[d]
		}
	}
	w := m.head.DFlareNorm
	if stage < m.cfg.Layers {
		w = m.layers[stage].DFlareNorm
	}
	rmsNorm(mixed, mixed, w, m.cfg.NormEps)
	return mixed
}

// WriteContextKV appends context K/V for token at position `pos` using the 4 captured target states.
func (m *MTPModel) WriteContextKV(targets [4][]float32, pos int) error {
	kvDim := m.cfg.KVHeads * m.cfg.HeadDim
	need := (pos + 1) * kvDim
	for l := 0; l < m.cfg.Layers; l++ {
		if len(m.kvK[l]) < need {
			nc := len(m.kvK[l]) * 2
			if nc < need {
				nc = need
			}
			nk := make([]float32, nc)
			nv := make([]float32, nc)
			copy(nk, m.kvK[l])
			copy(nv, m.kvV[l])
			m.kvK[l], m.kvV[l] = nk, nv
		}
		ctxIn := m.mixContext(targets, l)
		kv := make([]float32, 2*kvDim)
		if err := m.layers[l].KVCtxProj.MatVec(ctxIn, kv); err != nil {
			return err
		}
		k := kv[:kvDim]
		v := kv[kvDim:]
		for h := 0; h < m.cfg.KVHeads; h++ {
			sl := k[h*m.cfg.HeadDim : (h+1)*m.cfg.HeadDim]
			rmsNorm(sl, sl, m.layers[l].KNormCtx, m.cfg.NormEps)
		}
		m.applyRoPE(k, m.cfg.KVHeads, pos)
		off := pos * kvDim
		copy(m.kvK[l][off:off+kvDim], k)
		copy(m.kvV[l][off:off+kvDim], v)
	}
	m.kvLen = pos + 1
	return nil
}

func (m *MTPModel) Rollback(pos int) {
	m.kvLen = pos
}

// DraftBlock proposes up to (BlockSize-1) greedy draft tokens starting after `anchorTok` at `anchorPos`.
func (m *MTPModel) DraftBlock(anchorTok, anchorPos int, targets [4][]float32) ([]int, error) {
	B := m.cfg.BlockSize
	dim := m.cfg.HiddenSize
	qDim := m.cfg.Heads * m.cfg.HeadDim
	kvDim := m.cfg.KVHeads * m.cfg.HeadDim
	inter := m.cfg.IntermediateSize
	kvGroup := m.cfg.Heads / m.cfg.KVHeads
	invSqrtD := float32(1.0 / math.Sqrt(float64(m.cfg.HeadDim)))

	hidden := make([][]float32, B)
	hidden[0] = make([]float32, dim)
	if err := m.embed.ReadRow(anchorTok, hidden[0]); err != nil {
		return nil, err
	}
	rmsNorm(hidden[0], hidden[0], m.embedNorm, m.textCfg.NormEps)
	for b := 1; b < B; b++ {
		hidden[b] = append([]float32(nil), m.maskEmbed...)
	}

	var residual [][]float32
	normed := make([][]float32, B)
	for b := 0; b < B; b++ {
		normed[b] = make([]float32, dim)
	}

	for l := 0; l < m.cfg.Layers; l++ {
		ly := m.layers[l]
		if residual == nil {
			residual = make([][]float32, B)
			for b := 0; b < B; b++ {
				residual[b] = append([]float32(nil), hidden[b]...)
				rmsNorm(normed[b], hidden[b], ly.InputNorm, m.cfg.NormEps)
			}
		} else {
			for b := 0; b < B; b++ {
				for d := 0; d < dim; d++ {
					residual[b][d] += hidden[b][d]
				}
				rmsNorm(normed[b], residual[b], ly.InputNorm, m.cfg.NormEps)
			}
		}

		qkvOut := make([][]float32, B)
		for b := 0; b < B; b++ {
			qkvOut[b] = make([]float32, qDim+2*kvDim)
		}
		if err := ly.QKVProj.LinearBatch(normed, qkvOut); err != nil {
			return nil, err
		}

		qs := make([][]float32, B)
		ks := make([][]float32, B)
		vs := make([][]float32, B)
		for b := 0; b < B; b++ {
			qs[b] = qkvOut[b][:qDim]
			ks[b] = qkvOut[b][qDim : qDim+kvDim]
			vs[b] = qkvOut[b][qDim+kvDim:]
			for h := 0; h < m.cfg.Heads; h++ {
				sl := qs[b][h*m.cfg.HeadDim : (h+1)*m.cfg.HeadDim]
				rmsNorm(sl, sl, ly.QNorm, m.cfg.NormEps)
			}
			for h := 0; h < m.cfg.KVHeads; h++ {
				sl := ks[b][h*m.cfg.HeadDim : (h+1)*m.cfg.HeadDim]
				rmsNorm(sl, sl, ly.KNorm, m.cfg.NormEps)
			}
			m.applyRoPE(qs[b], m.cfg.Heads, anchorPos+b)
			m.applyRoPE(ks[b], m.cfg.KVHeads, anchorPos+b)
		}

		// Non-causal block attention over [0..ctxStart..m.kvLen-1] + [0..B-1].
		ctxStart := 0
		if ly.IsLocal {
			win := m.cfg.SlidingWindowSize + B - 1
			if m.kvLen+B > win {
				ctxStart = m.kvLen + B - win
				if ctxStart > m.kvLen {
					ctxStart = m.kvLen
				}
			}
		}
		nCtx := m.kvLen - ctxStart
		attnOuts := make([][]float32, B)
		for b := 0; b < B; b++ {
			attnOuts[b] = make([]float32, qDim)
			scores := make([]float32, nCtx+B)
			for h := 0; h < m.cfg.Heads; h++ {
				kvh := h / kvGroup
				qh := qs[b][h*m.cfg.HeadDim : (h+1)*m.cfg.HeadDim]
				mx := float32(-1e30)
				for i := 0; i < nCtx; i++ {
					kh := m.kvK[l][(ctxStart+i)*kvDim+kvh*m.cfg.HeadDim:]
					var dot float32
					for d := 0; d < m.cfg.HeadDim; d++ {
						dot += qh[d] * kh[d]
					}
					sc := dot * invSqrtD
					scores[i] = sc
					if sc > mx {
						mx = sc
					}
				}
				for j := 0; j < b+B-b; j++ {
					kh := ks[j][kvh*m.cfg.HeadDim:]
					var dot float32
					for d := 0; d < m.cfg.HeadDim; d++ {
						dot += qh[d] * kh[d]
					}
					sc := dot * invSqrtD
					scores[nCtx+j] = sc
					if sc > mx {
						mx = sc
					}
				}
				var den float32
				for i := range scores {
					scores[i] = float32(math.Exp(float64(scores[i] - mx)))
					den += scores[i]
				}
				invDen := 1.0 / den
				oh := attnOuts[b][h*m.cfg.HeadDim : (h+1)*m.cfg.HeadDim]
				for i := 0; i < nCtx; i++ {
					w := scores[i] * invDen
					vh := m.kvV[l][(ctxStart+i)*kvDim+kvh*m.cfg.HeadDim:]
					for d := 0; d < m.cfg.HeadDim; d++ {
						oh[d] += w * vh[d]
					}
				}
				for j := 0; j < B; j++ {
					w := scores[nCtx+j] * invDen
					vh := vs[j][kvh*m.cfg.HeadDim:]
					for d := 0; d < m.cfg.HeadDim; d++ {
						oh[d] += w * vh[d]
					}
				}
			}
		}

		oOut := make([][]float32, B)
		for b := 0; b < B; b++ {
			oOut[b] = make([]float32, dim)
		}
		if err := ly.OProj.LinearBatch(attnOuts, oOut); err != nil {
			return nil, err
		}
		for b := 0; b < B; b++ {
			for d := 0; d < dim; d++ {
				residual[b][d] += oOut[b][d]
			}
			rmsNorm(normed[b], residual[b], ly.PostAttnNorm, m.cfg.NormEps)
		}

		guOut := make([][]float32, B)
		actOut := make([][]float32, B)
		for b := 0; b < B; b++ {
			guOut[b] = make([]float32, 2*inter)
			actOut[b] = make([]float32, inter)
		}
		if err := ly.GateUpProj.LinearBatch(normed, guOut); err != nil {
			return nil, err
		}
		for b := 0; b < B; b++ {
			gate := guOut[b][:inter]
			up := guOut[b][inter:]
			for i := 0; i < inter; i++ {
				actOut[b][i] = (gate[i] * sigmoid(gate[i])) * up[i]
			}
		}
		if err := ly.DownProj.LinearBatch(actOut, hidden); err != nil {
			return nil, err
		}
	}

	// Final norm on proposal rows 1..B-1
	propRows := make([][]float32, B-1)
	for b := 1; b < B; b++ {
		propRows[b-1] = make([]float32, dim)
		for d := 0; d < dim; d++ {
			residual[b][d] += hidden[b][d]
		}
		rmsNorm(propRows[b-1], residual[b], m.norm, m.cfg.NormEps)
	}

	vocabPadded, _ := m.unembed.Shape()
	baseLogits := make([][]float32, B-1)
	for s := range baseLogits {
		baseLogits[s] = make([]float32, vocabPadded)
	}
	if err := m.unembed.LinearBatch(propRows, baseLogits); err != nil {
		return nil, err
	}

	fRNN := m.mixContext(targets, m.cfg.Layers)
	rank := m.cfg.MarkovRank
	state := make([]float32, rank)
	prevEmb := make([]float32, rank)
	rnnIn := make([]float32, 2*rank+2*dim)
	rnnOut := make([]float32, 3*rank)
	latent := make([]float32, rank)
	corrHidden := make([]float32, dim)
	corrLogits := make([]float32, vocabPadded)

	unpadded := m.textCfg.UnpaddedVocabSize
	if unpadded <= 0 || unpadded > vocabPadded {
		unpadded = vocabPadded
	}

	prevTok := anchorTok
	draft := make([]int, B-1)
	for step := 0; step < B-1; step++ {
		if err := m.head.MarkovW1.ReadRow(prevTok, prevEmb); err != nil {
			return nil, err
		}
		copy(rnnIn[0:rank], state)
		copy(rnnIn[rank:2*rank], prevEmb)
		copy(rnnIn[2*rank:2*rank+dim], propRows[step])
		copy(rnnIn[2*rank+dim:], fRNN)
		if err := m.head.RNNProjW.MatVec(rnnIn, rnnOut); err != nil {
			return nil, err
		}
		for i := range rnnOut {
			rnnOut[i] += m.head.RNNProjB[i]
		}
		for i := 0; i < rank; i++ {
			g := sigmoid(rnnOut[i])
			c := float32(math.Tanh(float64(rnnOut[rank+i])))
			o := float32(math.Tanh(float64(rnnOut[2*rank+i])))
			state[i] = g*state[i] + (1.0-g)*c
			latent[i] = o
		}
		if err := m.head.HiddenOutW.MatVec(latent, corrHidden); err != nil {
			return nil, err
		}
		for i := range corrHidden {
			corrHidden[i] += m.head.HiddenOutB[i]
		}
		if err := m.unembed.MatVec(corrHidden, corrLogits); err != nil {
			return nil, err
		}
		bestID := 0
		bestVal := float32(-1e30)
		bl := baseLogits[step]
		for id := 0; id < unpadded; id++ {
			v := bl[id] + corrLogits[id]
			if v > bestVal {
				bestVal = v
				bestID = id
			}
		}
		draft[step] = bestID
		prevTok = bestID
	}
	return draft, nil
}
