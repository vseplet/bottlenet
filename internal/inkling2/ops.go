package inkling2

import (
	"math"
)

func rmsNorm(dst, x, weight []float32, eps float64) {
	fastRMSNorm(dst, x, weight, eps)
}

func sigmoid(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

// l2Clip optionally applies per-element scale, then caps each head's L2 norm at threshold.
func l2Clip(x, scale []float32, nHeads, headDim int, threshold float32) {
	fastL2Clip(x, scale, nHeads, headDim, threshold)
}

// situ computes beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb) from fused
// interleaved w13 output [gate_0, up_0, gate_1, up_1, ...].
func situ(dst, gateUp []float32, inter int, gateBeta, upBeta float32) {
	for i := 0; i < inter; i++ {
		g := gateUp[2*i]
		u := gateUp[2*i+1]
		tg := float32(math.Tanh(float64(g / gateBeta)))
		tu := float32(math.Tanh(float64(u / upBeta)))
		dst[i] = (gateBeta * tg * sigmoid(g)) * (upBeta * tu)
	}
}

// attnResMix computes depth-wise attention over normalized [blocks..., cur] for each query vector.
func attnResMix(blocks [][]float32, cur []float32, queries [][]float32, eps float64) [][]float32 {
	if outs, ok := fastAttnResMix(blocks, cur, queries, eps); ok {
		return outs
	}
	nStates := len(blocks) + 1
	dim := len(cur)
	normed := make([][]float32, nStates)
	for i, b := range blocks {
		buf := make([]float32, dim)
		rmsNorm(buf, b, nil, eps)
		normed[i] = buf
	}
	curNorm := make([]float32, dim)
	rmsNorm(curNorm, cur, nil, eps)
	normed[len(blocks)] = curNorm

	scale := float32(1.0 / math.Sqrt(float64(dim)))
	outs := make([][]float32, len(queries))
	scores := make([]float32, nStates)
	for qi, q := range queries {
		mx := float32(math.Inf(-1))
		for si, st := range normed {
			var dot float32
			for d, v := range st {
				dot += v * q[d]
			}
			scores[si] = dot * scale
			if scores[si] > mx {
				mx = scores[si]
			}
		}
		var den float32
		for si := range scores {
			scores[si] = float32(math.Exp(float64(scores[si] - mx)))
			den += scores[si]
		}
		out := make([]float32, dim)
		for si, st := range normed {
			w := scores[si] / den
			for d, v := range st {
				out[d] += w * v
			}
		}
		outs[qi] = out
	}
	return outs
}

type LoopController struct {
	Down, Gain, Forget *Matrix
}

// loopControl computes (1 - forget)*cur + gain*message, gated on rms_norm([cur; message]).
func (c *LoopController) Apply(cur, message []float32, eps float64) ([]float32, error) {
	dim := len(cur)
	out := make([]float32, dim)
	if fastLoopCtrlApply(c, cur, message, out, eps) {
		return out, nil
	}
	gateIn := make([]float32, 2*dim)
	rmsNorm(gateIn[:dim], cur, nil, eps)
	rmsNorm(gateIn[dim:], message, nil, eps)

	rank, _ := c.Down.Shape()
	gate := make([]float32, rank)
	if err := c.Down.MatVec(gateIn, gate); err != nil {
		return nil, err
	}
	gain := make([]float32, dim)
	forget := make([]float32, dim)
	if c.Gain.IsPinned() && c.Forget.IsPinned() {
		runPinnedBatch([]matBatchJob{
			{m: c.Gain, x: gate, out: gain},
			{m: c.Forget, x: gate, out: forget},
		})
	} else {
		if err := c.Gain.MatVec(gate, gain); err != nil {
			return nil, err
		}
		if err := c.Forget.MatVec(gate, forget); err != nil {
			return nil, err
		}
	}
	fastLoopCtrlCombine(cur, message, gain, forget, out)
	return out, nil
}

// shortConvStep runs 1D depthwise causal short convolution + residual, updating ring history.
// staticW has shape [channels * kernelSize] laid out as [ch*kernelSize + tap] (tap 0 = oldest, tap K-1 = newest)
// when staticIsRowMajor is true, or [tap*channels + ch] when false (global static_w: [4, 1024]).
type ConvState struct {
	histBuf *SharedBuf  // contiguous [(kernelSize-1)*channels] float32 in Metal-shared memory
	buf     [][]float32 // [kernelSize-1][channels] views into histBuf
	out     []float32
	recBuf  []float32   // optional [8*channels] history of inputs during VerifyBatch
	ch      int
	kSize   int
}

func (c *ConvState) Reset() {
	if c == nil {
		return
	}
	if c.histBuf != nil {
		s := c.histBuf.Float32Slice()
		for i := range s {
			s[i] = 0
		}
	}
}

func NewConvState(kernelSize, channels int) *ConvState {
	nHist := kernelSize - 1
	sb := allocSharedBuf((nHist + 8) * channels * 4)
	flat := sb.Float32Slice()
	buf := make([][]float32, nHist)
	for i := range buf {
		buf[i] = flat[i*channels : (i+1)*channels]
	}
	return &ConvState{
		histBuf: sb,
		buf:     buf,
		out:     make([]float32, channels),
		recBuf:  flat[nHist*channels : (nHist+8)*channels],
		ch:      channels,
		kSize:   kernelSize,
	}
}

func (s *ConvState) RecordInput(b int, cur []float32) {
	if b < 0 || b >= 8 {
		return
	}
	if len(s.recBuf) < 8*s.ch {
		s.recBuf = make([]float32, 8*s.ch)
	}
	copy(s.recBuf[b*s.ch:(b+1)*s.ch], cur)
}

func (s *ConvState) Rollback(savedHist []float32, acceptLen int) {
	nHist := s.kSize - 1
	for row := 0; row < nHist; row++ {
		idx := acceptLen + row
		if idx < nHist {
			copy(s.buf[row], savedHist[idx*s.ch:(idx+1)*s.ch])
		} else {
			ri := idx - nHist
			copy(s.buf[row], s.recBuf[ri*s.ch:(ri+1)*s.ch])
		}
	}
}

func (s *ConvState) Step(cur, staticW []float32, staticTapMajor bool, dynTaps []float32, kernelSize, nHeads int) []float32 {
	out := make([]float32, len(cur))
	s.StepInto(out, cur, staticW, staticTapMajor, dynTaps, kernelSize, nHeads)
	return out
}

func (s *ConvState) StepReuse(cur, staticW []float32, staticTapMajor bool, dynTaps []float32, kernelSize, nHeads int) []float32 {
	if len(s.out) < len(cur) {
		s.out = make([]float32, len(cur))
	}
	out := s.out[:len(cur)]
	s.StepInto(out, cur, staticW, staticTapMajor, dynTaps, kernelSize, nHeads)
	return out
}

func (s *ConvState) StepInto(out, cur, staticW []float32, staticTapMajor bool, dynTaps []float32, kernelSize, nHeads int) {
	mult := 1
	if dynTaps != nil {
		mult = 2
	}
	scale := float32(1.0 / math.Sqrt(float64(mult*kernelSize+1)))
	if fastSConvStep(out, cur, staticW, staticTapMajor, dynTaps, s.buf, kernelSize, nHeads, scale) {
		return
	}
	ch := len(cur)
	// Window: s.buf[0] (oldest, lag K-1) .. s.buf[K-2] (lag 1), cur (lag 0).
	// When staticTapMajor is true (global static_w [K, ch]), tap index is backward
	// distance: staticW[0*ch+c] weights cur (lag 0), staticW[lag*ch+c] weights lag steps back.
	// When staticTapMajor is false (Conv1d [ch, 1, K]), staticW[c*K+0] is oldest (lag K-1)
	// and staticW[c*K+(K-1)] weights cur (lag 0).
	for c := 0; c < ch; c++ {
		var acc float32
		if staticTapMajor {
			acc += cur[c] * staticW[c]
			for lag := 1; lag < kernelSize; lag++ {
				acc += s.buf[kernelSize-1-lag][c] * staticW[lag*ch+c]
			}
		} else {
			for tap := 0; tap < kernelSize-1; tap++ {
				acc += s.buf[tap][c] * staticW[c*kernelSize+tap]
			}
			acc += cur[c] * staticW[c*kernelSize+(kernelSize-1)]
		}
		out[c] = acc
	}
	if dynTaps != nil {
		headDim := ch / nHeads
		for h := 0; h < nHeads; h++ {
			base := h * headDim
			// dynTaps[h*kernelSize + lag]: lag 0 = cur, lag 1 = s.buf[K-2], ...
			t0 := dynTaps[h*kernelSize]
			for d := 0; d < headDim; d++ {
				out[base+d] += cur[base+d] * t0
			}
			for lag := 1; lag < kernelSize; lag++ {
				tl := dynTaps[h*kernelSize+lag]
				hist := s.buf[kernelSize-1-lag]
				for d := 0; d < headDim; d++ {
					out[base+d] += hist[base+d] * tl
				}
			}
		}
	}
	for c := 0; c < ch; c++ {
		out[c] = (cur[c] + out[c]) * scale
	}
	// Shift history
	for i := 0; i < kernelSize-2; i++ {
		copy(s.buf[i], s.buf[i+1])
	}
	copy(s.buf[kernelSize-2], cur)
}

func routeExperts(logits, bias []float32, k int, scale float32) ([]int, []float32) {
	n := len(logits)
	var scoresBuf [256]float32
	var selBuf [256]float32
	var usedBuf [256]bool
	scores := scoresBuf[:n]
	sel := selBuf[:n]
	used := usedBuf[:n]
	if n > 256 {
		scores = make([]float32, n)
		sel = make([]float32, n)
		used = make([]bool, n)
	} else {
		for i := 0; i < n; i++ {
			used[i] = false
		}
	}
	for i, v := range logits {
		s := sigmoid(v)
		scores[i] = s
		if bias != nil {
			sel[i] = s + bias[i]
		} else {
			sel[i] = s
		}
	}
	ids := make([]int, k)
	var sum float32
	for j := 0; j < k; j++ {
		best := -1
		bestVal := float32(-1e30)
		for i := 0; i < n; i++ {
			if !used[i] && sel[i] > bestVal {
				bestVal = sel[i]
				best = i
			}
		}
		used[best] = true
		ids[j] = best
		sum += scores[best]
	}
	weights := make([]float32, k)
	denom := sum + 1e-20
	for i, id := range ids {
		weights[i] = (scores[id] / denom) * scale
	}
	return ids, weights
}
