//go:build !darwin || !arm64 || !cgo

package inkling2

import "unsafe"

type SharedBuf struct {
	data []byte
}

func allocSharedBuf(n int) *SharedBuf {
	if n == 0 {
		return nil
	}
	return &SharedBuf{data: make([]byte, n)}
}

func freeSharedBuf(b *SharedBuf) {
	if b != nil {
		b.data = nil
	}
}

func (b *SharedBuf) Bytes() []byte {
	if b == nil {
		return nil
	}
	return b.data
}

func (b *SharedBuf) IsMetal() bool { return false }

func (b *SharedBuf) Uint16Slice() []uint16 {
	if b == nil || len(b.data) < 2 {
		return nil
	}
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b.data[0])), len(b.data)/2)
}

func (b *SharedBuf) Float32Slice() []float32 {
	if b == nil || len(b.data) < 4 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b.data[0])), len(b.data)/4)
}

func metalRunAttnAndWO(q, r, sinks, gate, relProj []float32, dRel int,
	kBuf, vBuf *SharedBuf, wo *Matrix, woOut []float32,
	heads, kvHeads, headDim int, isSWA bool, window, pos, startPos int, invSqrtD float32) bool {
	return false
}

func metalRunMatrix(m *Matrix, x, out []float32) bool { return false }
func metalRunMatMulti(m *Matrix, xs, outs [][]float32) bool { return false }
func metalRunQ8Gemm(m *Matrix, xs, outs [][]float32) bool   { return false }

type verifyExpInput struct {
	ep     *ExpertPair
	raw13  *SharedBuf
	sc13   *SharedBuf
	raw2   *SharedBuf
	sc2    *SharedBuf
	tokIdx []int
	wts    []float32
}

func metalRunMoEVerify(items []verifyExpInput, xs, outs [][]float32, hidden, inter int, gateBeta, upBeta float32) bool {
	return false
}

func metalRunMoEGGUF(items []verifyExpInput, xs, outs [][]float32, tokPos [][]int, tokWts [][]float32, hidden, inter int, gateBeta, upBeta float32) bool {
	return false
}

func metalRunMoENVFP4(items []verifyExpInput, xs, outs [][]float32, tokPos [][]int, tokWts [][]float32, hidden, inter int, gateBeta, upBeta float32) bool {
	return false
}

func metalRunAttnBatch(qs, rs, sinks, gates [][]float32, relProj []float32, dRel int,
	kBuf, vBuf *SharedBuf, isQ4 bool, outs [][]float32,
	heads, kvHeads, headDim int, isSWA bool, window, basePos int, invSqrtD float32) bool {
	return false
}
func metalRunBatch(jobs []matBatchJob) bool           { return false }
func metalRunMoEBatch(experts []*ExpertPair, streamed []StreamedExpert, idxs []int, ids []int,
	x, weights, out []float32, hidden, inter int, gateBeta, upBeta float32) bool {
	return false
}
