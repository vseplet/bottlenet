//go:build darwin && arm64 && cgo

package inkling2

/*
#cgo CFLAGS: -O3 -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include "metal_darwin.h"
*/
import "C"
import (
	"os"
	"runtime"
	"sync"
	"unsafe"
)

type SharedBuf struct {
	handle unsafe.Pointer
	data   []byte
}

var (
	metalInitOnce sync.Once
	metalReady    bool
)

func initMetal() bool {
	metalInitOnce.Do(func() {
		if os.Getenv("INKLING_NO_METAL") == "1" {
			return
		}
		ok := C.metal_init(
			(*C.float)(unsafe.Pointer(&fp8Values[0])),
			(*C.float)(unsafe.Pointer(&e2m1[0])),
			(*C.float)(unsafe.Pointer(&ue8m0Values[0])),
		)
		metalReady = ok != 0
	})
	return metalReady
}

func allocSharedBuf(n int) *SharedBuf {
	if n == 0 {
		return nil
	}
	if initMetal() {
		var contents unsafe.Pointer
		h := C.metal_alloc_buf(C.size_t(n), &contents)
		if h != nil && contents != nil {
			return &SharedBuf{
				handle: h,
				data:   unsafe.Slice((*byte)(contents), n),
			}
		}
	}
	return &SharedBuf{data: make([]byte, n)}
}

func freeSharedBuf(b *SharedBuf) {
	if b == nil {
		return
	}
	if b.handle != nil {
		C.metal_free_buf(b.handle)
		b.handle = nil
	}
	b.data = nil
}

func (b *SharedBuf) Bytes() []byte {
	if b == nil {
		return nil
	}
	return b.data
}

func (b *SharedBuf) IsMetal() bool {
	return b != nil && b.handle != nil
}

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
	if !initMetal() || !kBuf.IsMetal() || !vBuf.IsMetal() {
		return false
	}
	wo.mu.RLock()
	wrb := wo.rawBuf
	wo.mu.RUnlock()
	if !wrb.IsMetal() {
		return false
	}
	var rp *C.float
	relLimit := 0
	if len(relProj) > 0 && dRel > 0 {
		relLimit = len(relProj) / dRel
		rp = (*C.float)(unsafe.Pointer(&relProj[0]))
	}
	swa := C.int(0)
	if isSWA {
		swa = 1
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(&q[0])
	pinner.Pin(&r[0])
	pinner.Pin(&sinks[0])
	pinner.Pin(&gate[0])
	pinner.Pin(&woOut[0])
	if rp != nil {
		pinner.Pin(&relProj[0])
	}
	return C.metal_run_attn_and_wo(
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.float)(unsafe.Pointer(&r[0])),
		(*C.float)(unsafe.Pointer(&sinks[0])),
		(*C.float)(unsafe.Pointer(&gate[0])),
		rp, C.int(relLimit), C.int(dRel),
		kBuf.handle, vBuf.handle,
		wrb.handle, C.int(wo.rows), C.int(wo.cols), C.int(wo.kind), C.float(wo.globalScale),
		(*C.float)(unsafe.Pointer(&woOut[0])),
		C.int(heads), C.int(kvHeads), C.int(headDim),
		swa, C.int(window), C.int(pos), C.int(startPos), C.float(invSqrtD),
	) != 0
}

func metalRunMatrix(m *Matrix, x, out []float32) bool {
	if !initMetal() {
		return false
	}
	m.mu.RLock()
	rb, sb := m.rawBuf, m.scaleBuf
	m.mu.RUnlock()
	if !rb.IsMetal() || (m.scaleBytes > 0 && !sb.IsMetal()) {
		return false
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	pinner.Pin(&x[0])
	pinner.Pin(&out[0])
	var sh unsafe.Pointer
	if sb != nil {
		sh = sb.handle
	}
	cjob := (*C.MetalMatJob)(C.malloc(C.size_t(unsafe.Sizeof(C.MetalMatJob{}))))
	defer C.free(unsafe.Pointer(cjob))
	*cjob = C.MetalMatJob{
		raw_buf:      rb.handle,
		scale_buf:    sh,
		x:            (*C.float)(unsafe.Pointer(&x[0])),
		out:          (*C.float)(unsafe.Pointer(&out[0])),
		rows:         C.int(m.rows),
		cols:         C.int(m.cols),
		kind:         C.int(m.kind),
		global_scale: C.float(m.globalScale),
	}
	return C.metal_run_batch(cjob, 1) != 0
}

func metalRunQ8Gemm(m *Matrix, xs, outs [][]float32) bool {
	nb := len(xs)
	if nb <= 0 || nb > 128 || m == nil || m.kind != KindQ8_0 || !initMetal() {
		return false
	}
	m.mu.RLock()
	rb, sb := m.rawBuf, m.scaleBuf
	rows, cols := m.rows, m.cols
	m.mu.RUnlock()
	if !rb.IsMetal() || sb == nil || !sb.IsMetal() || cols > 3072 || cols%32 != 0 {
		return false
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	xPtrs := make([]*C.float, nb)
	oPtrs := make([]*C.float, nb)
	for i := 0; i < nb; i++ {
		if len(xs[i]) < cols || len(outs[i]) < rows {
			return false
		}
		pinner.Pin(&xs[i][0])
		pinner.Pin(&outs[i][0])
		xPtrs[i] = (*C.float)(unsafe.Pointer(&xs[i][0]))
		oPtrs[i] = (*C.float)(unsafe.Pointer(&outs[i][0]))
	}
	return C.metal_run_q8_gemm(rb.handle, sb.handle, C.int(rows), C.int(cols), &xPtrs[0], &oPtrs[0], C.int(nb)) != 0
}

func metalRunMatMulti(m *Matrix, xs, outs [][]float32) bool {
	nb := len(xs)
	if nb <= 0 || nb > 8 || !initMetal() {
		return false
	}
	m.mu.RLock()
	rb, sb := m.rawBuf, m.scaleBuf
	rows, cols, kind, gs := m.rows, m.cols, m.kind, m.globalScale
	m.mu.RUnlock()
	if !rb.IsMetal() || (m.scaleBytes > 0 && !sb.IsMetal()) {
		return false
	}
	var sh unsafe.Pointer
	if sb != nil {
		sh = sb.handle
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	var xPtrs [8]*C.float
	var oPtrs [8]*C.float
	for i := 0; i < nb; i++ {
		pinner.Pin(&xs[i][0])
		pinner.Pin(&outs[i][0])
		xPtrs[i] = (*C.float)(unsafe.Pointer(&xs[i][0]))
		oPtrs[i] = (*C.float)(unsafe.Pointer(&outs[i][0]))
	}
	return C.metal_run_mat_multi(rb.handle, sh, C.int(rows), C.int(cols), C.int(kind), C.float(gs),
		&xPtrs[0], &oPtrs[0], C.int(nb)) != 0
}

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
	nExp := len(items)
	nTok := len(xs)
	if nExp == 0 || nTok <= 0 || nTok > 8 || !initMetal() {
		return false
	}
	for _, it := range items {
		if len(it.tokIdx) > 8 || it.ep.W13.kind != KindNVFP4 {
			return false
		}
	}
	cexp := (*[128]C.MetalVerifyExpert)(C.malloc(C.size_t(nExp) * C.size_t(unsafe.Sizeof(C.MetalVerifyExpert{}))))
	defer C.free(unsafe.Pointer(cexp))
	for i, it := range items {
		var r13, s13, r2, s2 *SharedBuf
		if it.raw13 != nil {
			r13, s13 = it.raw13, it.sc13
		} else {
			it.ep.W13.mu.RLock()
			r13, s13 = it.ep.W13.rawBuf, it.ep.W13.scaleBuf
			it.ep.W13.mu.RUnlock()
		}
		if it.raw2 != nil {
			r2, s2 = it.raw2, it.sc2
		} else {
			it.ep.W2.mu.RLock()
			r2, s2 = it.ep.W2.rawBuf, it.ep.W2.scaleBuf
			it.ep.W2.mu.RUnlock()
		}
		if !r13.IsMetal() || !s13.IsMetal() || !r2.IsMetal() || !s2.IsMetal() {
			return false
		}
		cexp[i] = C.MetalVerifyExpert{
			w13_raw:   r13.handle,
			w13_scale: s13.handle,
			w13_gs:    C.float(it.ep.W13.globalScale),
			w2_raw:    r2.handle,
			w2_scale:  s2.handle,
			w2_gs:     C.float(it.ep.W2.globalScale),
			kind:      C.int(it.ep.W13.kind),
			nb:        C.int(len(it.tokIdx)),
		}
		for bi, tidx := range it.tokIdx {
			cexp[i].tok_idx[bi] = C.int(tidx)
			cexp[i].wt[bi] = C.float(it.wts[bi])
		}
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	var xPtrs [8]*C.float
	var oPtrs [8]*C.float
	for t := 0; t < nTok; t++ {
		pinner.Pin(&xs[t][0])
		pinner.Pin(&outs[t][0])
		xPtrs[t] = (*C.float)(unsafe.Pointer(&xs[t][0]))
		oPtrs[t] = (*C.float)(unsafe.Pointer(&outs[t][0]))
	}
	return C.metal_run_moe_verify(&cexp[0], C.int(nExp), &xPtrs[0], &oPtrs[0], C.int(nTok),
		C.int(hidden), C.int(inter), C.float(gateBeta), C.float(upBeta)) != 0
}

func buildMetalGGUFExperts(items []verifyExpInput, nTok int) (*[128]C.MetalGGUFExpert, bool) {
	nExp := len(items)
	if nExp == 0 || nExp > 128 || nTok <= 0 || nTok > 1024 || !initMetal() {
		return nil, false
	}
	for _, it := range items {
		if len(it.tokIdx) == 0 || len(it.tokIdx) > C.METAL_GGUF_NB_MAX || len(it.wts) != len(it.tokIdx) || it.ep == nil || it.ep.W13.kind != KindGGML {
			return nil, false
		}
		for _, ti := range it.tokIdx {
			if ti < 0 || ti >= nTok {
				return nil, false
			}
		}
	}
	cexp := (*[128]C.MetalGGUFExpert)(C.malloc(C.size_t(nExp) * C.size_t(unsafe.Sizeof(C.MetalGGUFExpert{}))))
	for i, it := range items {
		var r13, r2 *SharedBuf
		if it.raw13 != nil {
			r13 = it.raw13
		} else {
			it.ep.W13.mu.RLock()
			r13 = it.ep.W13.rawBuf
			it.ep.W13.mu.RUnlock()
		}
		if it.raw2 != nil {
			r2 = it.raw2
		} else {
			it.ep.W2.mu.RLock()
			r2 = it.ep.W2.rawBuf
			it.ep.W2.mu.RUnlock()
		}
		if !r13.IsMetal() || !r2.IsMetal() {
			C.free(unsafe.Pointer(cexp))
			return nil, false
		}
		cexp[i] = C.MetalGGUFExpert{
			w13_raw:  r13.handle,
			w2_raw:   r2.handle,
			w13_gs:   C.float(it.ep.W13.globalScale),
			w2_gs:    C.float(it.ep.W2.globalScale),
			w13_type: C.int(it.ep.W13.ggmlType),
			w2_type:  C.int(it.ep.W2.ggmlType),
			nb:       C.int(len(it.tokIdx)),
		}
		for bi, tidx := range it.tokIdx {
			cexp[i].tok_idx[bi] = C.int(tidx)
			cexp[i].wt[bi] = C.float(it.wts[bi])
		}
	}
	return cexp, true
}

func metalRunMoEGGUF(items []verifyExpInput, xs, outs [][]float32, tokPos [][]int, tokWts [][]float32, hidden, inter int, gateBeta, upBeta float32) bool {
	nExp := len(items)
	nTok := len(xs)
	if nExp == 0 || nExp > 128 || nTok <= 0 || nTok > 1024 || !initMetal() {
		return false
	}
	if len(tokPos) != nTok || len(tokWts) != nTok {
		return false
	}
	k := len(tokPos[0])
	if k <= 0 || k > 16 {
		return false
	}
	for t := 0; t < nTok; t++ {
		if len(tokPos[t]) != k || len(tokWts[t]) != k {
			return false
		}
	}
	cexp, ok := buildMetalGGUFExperts(items, nTok)
	if !ok {
		return false
	}
	defer C.free(unsafe.Pointer(cexp))
	var pinner runtime.Pinner
	defer pinner.Unpin()
	ptrBytes := C.size_t(unsafe.Sizeof((*C.float)(nil)))
	xRaw := C.calloc(C.size_t(nTok), ptrBytes)
	oRaw := C.calloc(C.size_t(nTok), ptrBytes)
	if xRaw == nil || oRaw == nil {
		C.free(xRaw)
		C.free(oRaw)
		return false
	}
	defer C.free(xRaw)
	defer C.free(oRaw)
	xPtrs := unsafe.Slice((**C.float)(xRaw), nTok)
	oPtrs := unsafe.Slice((**C.float)(oRaw), nTok)
	for t := 0; t < nTok; t++ {
		if len(xs[t]) < hidden || len(outs[t]) < hidden {
			return false
		}
		pinner.Pin(&xs[t][0])
		pinner.Pin(&outs[t][0])
		xPtrs[t] = (*C.float)(unsafe.Pointer(&xs[t][0]))
		oPtrs[t] = (*C.float)(unsafe.Pointer(&outs[t][0]))
	}
	tokPosFlat := make([]int32, nTok*k)
	tokWtFlat := make([]float32, nTok*k)
	for t := 0; t < nTok; t++ {
		for j := 0; j < k; j++ {
			tokPosFlat[t*k+j] = int32(tokPos[t][j])
			tokWtFlat[t*k+j] = tokWts[t][j]
		}
	}
	pinner.Pin(&tokPosFlat[0])
	pinner.Pin(&tokWtFlat[0])
	tokPosPtr := (*C.int)(unsafe.Pointer(&tokPosFlat[0]))
	tokWtPtr := (*C.float)(unsafe.Pointer(&tokWtFlat[0]))
	return C.metal_run_moe_gguf(&cexp[0], C.int(nExp), &xPtrs[0], &oPtrs[0], C.int(nTok),
		C.int(hidden), C.int(inter), C.float(gateBeta), C.float(upBeta),
		tokPosPtr, tokWtPtr, C.int(k)) != 0
}

func metalRunMoENVFP4(items []verifyExpInput, xs, outs [][]float32, tokPos [][]int, tokWts [][]float32, hidden, inter int, gateBeta, upBeta float32) bool {
	nExp := len(items)
	nTok := len(xs)
	if nExp == 0 || nExp > 128 || nTok <= 0 || nTok > 1024 || !initMetal() {
		return false
	}
	cexp := (*[128]C.MetalNVFP4Expert)(C.malloc(C.size_t(nExp) * C.size_t(unsafe.Sizeof(C.MetalNVFP4Expert{}))))
	if cexp == nil {
		return false
	}
	defer C.free(unsafe.Pointer(cexp))
	for i, it := range items {
		if it.ep == nil || it.ep.W13.kind != KindNVFP4 || len(it.tokIdx) == 0 || len(it.tokIdx) > C.METAL_GGUF_NB_MAX {
			return false
		}
		it.ep.W13.mu.RLock()
		r13, s13 := it.ep.W13.rawBuf, it.ep.W13.scaleBuf
		gs13 := it.ep.W13.globalScale
		it.ep.W13.mu.RUnlock()
		it.ep.W2.mu.RLock()
		r2, s2 := it.ep.W2.rawBuf, it.ep.W2.scaleBuf
		gs2 := it.ep.W2.globalScale
		it.ep.W2.mu.RUnlock()
		if it.raw13 != nil {
			r13 = it.raw13
		}
		if it.sc13 != nil {
			s13 = it.sc13
		}
		if it.raw2 != nil {
			r2 = it.raw2
		}
		if it.sc2 != nil {
			s2 = it.sc2
		}
		if r13 == nil || s13 == nil || r2 == nil || s2 == nil ||
			!r13.IsMetal() || !s13.IsMetal() || !r2.IsMetal() || !s2.IsMetal() {
			return false
		}
		cexp[i] = C.MetalNVFP4Expert{
			w13_raw: r13.handle, w13_scale: s13.handle,
			w2_raw: r2.handle, w2_scale: s2.handle,
			w13_gs: C.float(gs13), w2_gs: C.float(gs2),
			nb: C.int(len(it.tokIdx)),
		}
		for bi, tidx := range it.tokIdx {
			cexp[i].tok_idx[bi] = C.int(tidx)
			cexp[i].wt[bi] = C.float(it.wts[bi])
		}
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	ptrBytes := C.size_t(unsafe.Sizeof((*C.float)(nil)))
	xRaw := C.calloc(C.size_t(nTok), ptrBytes)
	oRaw := C.calloc(C.size_t(nTok), ptrBytes)
	if xRaw == nil || oRaw == nil {
		C.free(xRaw)
		C.free(oRaw)
		return false
	}
	defer C.free(xRaw)
	defer C.free(oRaw)
	xPtrs := unsafe.Slice((**C.float)(xRaw), nTok)
	oPtrs := unsafe.Slice((**C.float)(oRaw), nTok)
	for t := 0; t < nTok; t++ {
		if len(xs[t]) < hidden || len(outs[t]) < hidden {
			return false
		}
		pinner.Pin(&xs[t][0])
		pinner.Pin(&outs[t][0])
		xPtrs[t] = (*C.float)(unsafe.Pointer(&xs[t][0]))
		oPtrs[t] = (*C.float)(unsafe.Pointer(&outs[t][0]))
	}
	return C.metal_run_moe_nvfp4(&cexp[0], C.int(nExp), &xPtrs[0], &oPtrs[0], C.int(nTok),
		C.int(hidden), C.int(inter), C.float(gateBeta), C.float(upBeta), nil, nil, 0) != 0
}

func metalRunAttnBatch(qs, rs, sinks, gates [][]float32, relProj []float32, dRel int,
	kBuf, vBuf *SharedBuf, isQ4 bool, outs [][]float32,
	heads, kvHeads, headDim int, isSWA bool, window, basePos int, invSqrtD float32) bool {
	nq := len(qs)
	if nq == 0 || nq > 128 || len(rs) != nq || len(sinks) != nq || len(gates) != nq || len(outs) != nq {
		return false
	}
	if !initMetal() || !kBuf.IsMetal() || !vBuf.IsMetal() || headDim != 128 {
		return false
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	ptrBytes := C.size_t(unsafe.Sizeof((*C.float)(nil)))
	qRaw := C.calloc(C.size_t(nq), ptrBytes)
	rRaw := C.calloc(C.size_t(nq), ptrBytes)
	sRaw := C.calloc(C.size_t(nq), ptrBytes)
	gRaw := C.calloc(C.size_t(nq), ptrBytes)
	oRaw := C.calloc(C.size_t(nq), ptrBytes)
	if qRaw == nil || rRaw == nil || sRaw == nil || gRaw == nil || oRaw == nil {
		C.free(qRaw)
		C.free(rRaw)
		C.free(sRaw)
		C.free(gRaw)
		C.free(oRaw)
		return false
	}
	defer C.free(qRaw)
	defer C.free(rRaw)
	defer C.free(sRaw)
	defer C.free(gRaw)
	defer C.free(oRaw)
	qPtrs := unsafe.Slice((**C.float)(qRaw), nq)
	rPtrs := unsafe.Slice((**C.float)(rRaw), nq)
	sPtrs := unsafe.Slice((**C.float)(sRaw), nq)
	gPtrs := unsafe.Slice((**C.float)(gRaw), nq)
	oPtrs := unsafe.Slice((**C.float)(oRaw), nq)
	for i := 0; i < nq; i++ {
		if len(qs[i]) < heads*headDim || len(gates[i]) < heads*headDim || len(outs[i]) < heads*headDim {
			return false
		}
		if dRel > 0 && len(rs[i]) < heads*dRel {
			return false
		}
		if len(sinks[i]) < heads {
			return false
		}
		pinner.Pin(&qs[i][0])
		pinner.Pin(&gates[i][0])
		pinner.Pin(&sinks[i][0])
		pinner.Pin(&outs[i][0])
		qPtrs[i] = (*C.float)(unsafe.Pointer(&qs[i][0]))
		gPtrs[i] = (*C.float)(unsafe.Pointer(&gates[i][0]))
		sPtrs[i] = (*C.float)(unsafe.Pointer(&sinks[i][0]))
		oPtrs[i] = (*C.float)(unsafe.Pointer(&outs[i][0]))
		if dRel > 0 {
			pinner.Pin(&rs[i][0])
			rPtrs[i] = (*C.float)(unsafe.Pointer(&rs[i][0]))
		}
	}
	var rp *C.float
	relLimit := 0
	if dRel > 0 && len(relProj) >= dRel {
		relLimit = len(relProj) / dRel
		pinner.Pin(&relProj[0])
		rp = (*C.float)(unsafe.Pointer(&relProj[0]))
	}
	q4, swa := C.int(0), C.int(0)
	if isQ4 {
		q4 = 1
	}
	if isSWA {
		swa = 1
	}
	return C.metal_run_attn_batch(&qPtrs[0], &rPtrs[0], &sPtrs[0], &gPtrs[0], &oPtrs[0],
		rp, C.int(relLimit), C.int(dRel), kBuf.handle, vBuf.handle, q4,
		C.int(nq), C.int(heads), C.int(kvHeads), C.int(headDim),
		swa, C.int(window), C.int(basePos), C.float(invSqrtD)) != 0
}

func metalRunBatch(jobs []matBatchJob) bool {
	if !initMetal() || len(jobs) == 0 || len(jobs) > 32 {
		return false
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	cjobs := (*[32]C.MetalMatJob)(C.malloc(C.size_t(len(jobs)) * C.size_t(unsafe.Sizeof(C.MetalMatJob{}))))
	defer C.free(unsafe.Pointer(cjobs))
	for i, jb := range jobs {
		var rb, sb *SharedBuf
		if jb.rawBuf != nil {
			rb, sb = jb.rawBuf, jb.scaleBuf
		} else if jb.raw == nil {
			jb.m.mu.RLock()
			rb, sb = jb.m.rawBuf, jb.m.scaleBuf
			jb.m.mu.RUnlock()
		}
		if !rb.IsMetal() || (jb.m.scaleBytes > 0 && !sb.IsMetal()) {
			return false
		}
		pinner.Pin(&jb.x[0])
		pinner.Pin(&jb.out[0])
		var sh unsafe.Pointer
		if sb != nil {
			sh = sb.handle
		}
		cjobs[i] = C.MetalMatJob{
			raw_buf:      rb.handle,
			scale_buf:    sh,
			x:            (*C.float)(unsafe.Pointer(&jb.x[0])),
			out:          (*C.float)(unsafe.Pointer(&jb.out[0])),
			rows:         C.int(jb.m.rows),
			cols:         C.int(jb.m.cols),
			kind:         C.int(jb.m.kind),
			global_scale: C.float(jb.m.globalScale),
		}
	}
	return C.metal_run_batch(&cjobs[0], C.int(len(jobs))) != 0
}

func metalRunMoEBatch(experts []*ExpertPair, streamed []StreamedExpert, idxs []int, ids []int,
	x, weights, out []float32, hidden, inter int, gateBeta, upBeta float32) bool {
	k := len(idxs)
	if !initMetal() || k == 0 || k > 32 {
		return false
	}
	var cexp [32]C.MetalMoEExpert
	var wts [32]float32
	for i, idx := range idxs {
		ep := experts[ids[idx]]
		wts[i] = weights[idx]
		var w13r, w13s, w2r, w2s *SharedBuf
		if streamed != nil && streamed[idx].W13RawBuf != nil {
			w13r, w13s = streamed[idx].W13RawBuf, streamed[idx].W13ScaleBuf
			w2r, w2s = streamed[idx].W2RawBuf, streamed[idx].W2ScaleBuf
		} else {
			ep.W13.mu.RLock()
			w13r, w13s = ep.W13.rawBuf, ep.W13.scaleBuf
			ep.W13.mu.RUnlock()
			ep.W2.mu.RLock()
			w2r, w2s = ep.W2.rawBuf, ep.W2.scaleBuf
			ep.W2.mu.RUnlock()
		}
		if !w13r.IsMetal() || !w2r.IsMetal() ||
			(ep.W13.scaleBytes > 0 && !w13s.IsMetal()) ||
			(ep.W2.scaleBytes > 0 && !w2s.IsMetal()) {
			return false
		}
		var s13, s2 unsafe.Pointer
		if w13s != nil {
			s13 = w13s.handle
		}
		if w2s != nil {
			s2 = w2s.handle
		}
		cexp[i] = C.MetalMoEExpert{
			w13_raw:       w13r.handle,
			w13_scale:     s13,
			w13_gs:        C.float(ep.W13.globalScale),
			w2_raw:        w2r.handle,
			w2_scale:      s2,
			w2_gs:         C.float(ep.W2.globalScale),
			kind:          C.int(ep.W13.kind),
			w13_ggml_type: C.int(ep.W13.ggmlType),
			w2_ggml_type:  C.int(ep.W2.ggmlType),
		}
	}
	return C.metal_run_moe_batch(
		&cexp[0], C.int(k),
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&wts[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(hidden), C.int(inter),
		C.float(gateBeta), C.float(upBeta),
	) != 0
}
