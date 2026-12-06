//go:build darwin && arm64 && cgo

package inkling2

/*
#cgo CFLAGS: -O3 -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework Foundation
#include <stdlib.h>
#include "metal_darwin.h"
#include "metal_core_darwin.h"
*/
import "C"
import (
	"fmt"
	"sync"
	"time"
	"unsafe"
)

type gpuCoreState struct {
	ready           bool
	cfg             C.GPUCoreConfig
	layers          []C.GPUCoreLayer
	outerLayers     []C.GPUCoreLayer
	outerReady      []bool
	outerFusedReady []bool
	outerSlots      []C.GPUCoreSlot
	slots           []C.GPUCoreSlot
	resHandles      []unsafe.Pointer
	ownedBufs       []*SharedBuf // keep all uploaded 1D weight / expert-table SharedBufs alive
}

func uploadF32Shared(s []float32, owned *[]*SharedBuf) unsafe.Pointer {
	if len(s) == 0 {
		return nil
	}
	sb := allocSharedBuf(len(s) * 4)
	if !sb.IsMetal() {
		return nil
	}
	copy(sb.Float32Slice(), s)
	*owned = append(*owned, sb)
	return sb.handle
}

func uploadF32Slice2D(ss [][]float32, owned *[]*SharedBuf) unsafe.Pointer {
	if len(ss) == 0 {
		return nil
	}
	dim := len(ss[0])
	sb := allocSharedBuf(len(ss) * dim * 4)
	if !sb.IsMetal() {
		return nil
	}
	dst := sb.Float32Slice()
	for i, v := range ss {
		copy(dst[i*dim:(i+1)*dim], v)
	}
	*owned = append(*owned, sb)
	return sb.handle
}

func makeMatRef(m *Matrix) (C.GPUMatRef, bool) {
	if m == nil {
		return C.GPUMatRef{}, false
	}
	m.mu.RLock()
	rb, sb := m.rawBuf, m.scaleBuf
	rows, cols, kind, gs := m.rows, m.cols, m.kind, m.globalScale
	m.mu.RUnlock()
	if !rb.IsMetal() {
		return C.GPUMatRef{}, false
	}
	var sh unsafe.Pointer
	if sb != nil && sb.IsMetal() {
		sh = sb.handle
	}
	return C.GPUMatRef{
		raw_buf:      rb.handle,
		scale_buf:    sh,
		rows:         C.int(rows),
		cols:         C.int(cols),
		kind:         C.int(kind),
		global_scale: C.float(gs),
	}, true
}

func (m *Model) initGPUCore() {
	if m.c.ModelType != "inkling2_loop" || !initMetal() {
		return
	}
	if C.metal_core_init() == 0 {
		return
	}
	t := m.c.Text
	l := t.Loop
	nCore := l.CoreEnd - l.CoreStart
	if nCore <= 0 || l.NumPasses <= 0 || t.HiddenSize > 2304 || t.Experts > 256 {
		return
	}

	st := &gpuCoreState{
		cfg: C.GPUCoreConfig{
			hidden:              C.int(t.HiddenSize),
			heads:               C.int(t.Heads),
			kv_heads:            C.int(t.KVHeads),
			head_dim:            C.int(t.HeadDim),
			d_rel:               C.int(t.DRel),
			sconv_k:             C.int(t.SConvKernelSize),
			window:              C.int(t.SlidingWindowSize),
			attn_res_block_size: C.int(t.AttnResBlockSize),
			experts:             C.int(t.Experts),
			active_experts:      C.int(t.ActiveExperts),
			inter:               C.int(t.IntermediateSize),
			core_start:          C.int(l.CoreStart),
			core_end:            C.int(l.CoreEnd),
			num_passes:          C.int(l.NumPasses),
			total_layers:        C.int(t.Layers),
			norm_eps:            C.float(t.NormEps),
			qk_l2_clip:          C.float(t.QKL2ClipThreshold),
			rel_l2_clip:         C.float(t.RelL2ClipThreshold),
			gate_beta:           C.float(t.MLPGateSoftcap),
			up_beta:             C.float(t.MLPUpSoftcap),
			route_scale:         C.float(t.RouteScale),
		},
		layers:          make([]C.GPUCoreLayer, nCore),
		outerLayers:     make([]C.GPUCoreLayer, t.Layers),
		outerReady:      make([]bool, t.Layers),
		outerFusedReady: make([]bool, t.Layers),
		outerSlots:      make([]C.GPUCoreSlot, t.Layers),
		slots:           make([]C.GPUCoreSlot, l.NumPasses*nCore),
	}

	// Build GPUCoreLayer descriptors for all outer layers (Attention + Router on GPU!)
	for phys := 0; phys < t.Layers; phys++ {
		if phys >= l.CoreStart && phys < l.CoreEnd {
			continue
		}
		lw := m.layers[phys]
		aw := lw.Attn
		gl := C.GPUCoreLayer{phys: C.int(phys)}
		if aw.IsSWA {
			gl.is_swa = 1
		}
		if len(aw.RelProj) > 0 && t.DRel > 0 {
			gl.rel_limit = C.int(len(aw.RelProj) / t.DRel)
		}
		if len(lw.AttnResQuery) > 0 {
			gl.attn_res_q_buf = uploadF32Slice2D(lw.AttnResQuery, &st.ownedBufs)
			gl.attn_res_nq = C.int(len(lw.AttnResQuery))
		}
		gl.mlp_res_q_buf = uploadF32Shared(lw.MLPResQuery, &st.ownedBufs)
		if aw.IsSWA {
			gl.norm_buf = uploadF32Shared(aw.Norm, &st.ownedBufs)
		} else {
			gl.q_norm_buf = uploadF32Shared(aw.QNorm, &st.ownedBufs)
			gl.k_norm_buf = uploadF32Shared(aw.KNorm, &st.ownedBufs)
			gl.v_norm_buf = uploadF32Shared(aw.VNorm, &st.ownedBufs)
		}
		gl.q_clip_buf = uploadF32Shared(aw.QClip, &st.ownedBufs)
		gl.rel_clip_buf = uploadF32Shared(aw.RelClip, &st.ownedBufs)
		gl.rel_proj_buf = uploadF32Shared(aw.RelProj, &st.ownedBufs)
		gl.k_conv_w_buf = uploadF32Shared(aw.KConvW, &st.ownedBufs)
		gl.v_conv_w_buf = uploadF32Shared(aw.VConvW, &st.ownedBufs)
		gl.attn_conv_w_buf = uploadF32Shared(aw.AttnConvW, &st.ownedBufs)
		gl.mlp_norm_buf = uploadF32Shared(lw.MLPNorm, &st.ownedBufs)
		gl.mlp_conv_w_buf = uploadF32Shared(lw.MLPConvW, &st.ownedBufs)
		gl.router_bias_buf = uploadF32Shared(lw.RouterBias, &st.ownedBufs)
		var ok1, ok2, ok3, ok4, ok5 bool
		gl.q_packed, ok1 = makeMatRef(aw.QPacked)
		gl.k_packed, ok2 = makeMatRef(aw.KPacked)
		gl.v_packed, ok3 = makeMatRef(aw.VPacked)
		gl.wo, ok4 = makeMatRef(aw.WO)
		gl.router, ok5 = makeMatRef(lw.Router)
		if ok1 && ok2 && ok3 && ok4 && ok5 {
			// If all outer experts for this layer are pinned in Metal RAM, build expert_table_buf for fused GPU pass.
			if (lw.ExpertKind == KindGGML || lw.ExpertKind == KindBF16 || lw.ExpertKind == KindNVFP4) && len(lw.Experts) > 0 {
				gl.expert_kind = C.int(lw.ExpertKind)
				gl.w13_ggml_type = C.int(lw.Experts[0].W13.GGMLType())
				gl.w2_ggml_type = C.int(lw.Experts[0].W2.GGMLType())
				descBytes := len(lw.Experts) * int(unsafe.Sizeof(C.GPUExpertDesc{}))
				etbl := allocSharedBuf(descBytes)
				if etbl.IsMetal() {
					descs := unsafe.Slice((*C.GPUExpertDesc)(unsafe.Pointer(&etbl.data[0])), len(lw.Experts))
					allPinned := true
					var layerRes []unsafe.Pointer
					for eid, ep := range lw.Experts {
						w13r, eok1 := makeMatRef(ep.W13)
						w2r, eok2 := makeMatRef(ep.W2)
						if !eok1 || !eok2 {
							allPinned = false
							break
						}
						descs[eid] = C.GPUExpertDesc{
							w13_raw: C.metal_buf_gpu_addr(w13r.raw_buf),
							w13_sc:  C.metal_buf_gpu_addr(w13r.scale_buf),
							w2_raw:  C.metal_buf_gpu_addr(w2r.raw_buf),
							w2_sc:   C.metal_buf_gpu_addr(w2r.scale_buf),
							w13_gs:  w13r.global_scale,
							w2_gs:   w2r.global_scale,
						}
						layerRes = append(layerRes, w13r.raw_buf, w2r.raw_buf)
						if w13r.scale_buf != nil {
							layerRes = append(layerRes, w13r.scale_buf)
						}
						if w2r.scale_buf != nil {
							layerRes = append(layerRes, w2r.scale_buf)
						}
					}
					if allPinned {
						st.ownedBufs = append(st.ownedBufs, etbl)
						gl.expert_table_buf = etbl.handle
						st.resHandles = append(st.resHandles, layerRes...)
						st.outerFusedReady[phys] = true
						lc := m.caches[phys]
						ac := lc.Attn
						if ac.KConv.histBuf.IsMetal() && ac.VConv.histBuf.IsMetal() &&
							ac.AttnConv.histBuf.IsMetal() && lc.MLPConv.histBuf.IsMetal() {
							var kBuf, vBuf *SharedBuf
							var isQ4 C.int
							if ac.KVQ4Bytes > 0 {
								kBuf, vBuf = ac.kq4Buf, ac.vq4Buf
								isQ4 = 1
							} else {
								kBuf, vBuf = ac.kBuf, ac.vBuf
							}
							if kBuf.IsMetal() && vBuf.IsMetal() {
								st.outerSlots[phys] = C.GPUCoreSlot{
									k_conv_hist:    ac.KConv.histBuf.handle,
									v_conv_hist:    ac.VConv.histBuf.handle,
									attn_conv_hist: ac.AttnConv.histBuf.handle,
									mlp_conv_hist:  lc.MLPConv.histBuf.handle,
									kv_k_buf:       kBuf.handle,
									kv_v_buf:       vBuf.handle,
									is_q4:          isQ4,
									kv_q4_bytes:    C.int(ac.KVQ4Bytes),
								}
							} else {
								st.outerFusedReady[phys] = false
							}
						} else {
							st.outerFusedReady[phys] = false
						}
					}
				}
			}
			st.outerLayers[phys] = gl
			st.outerReady[phys] = true
		}
	}

	for li := 0; li < nCore; li++ {
		phys := l.CoreStart + li
		lw := m.layers[phys]
		aw := lw.Attn

		// Require all core experts pinned in Metal SharedBuf and kind BF16 or NVFP4.
		if lw.ExpertKind != KindBF16 && lw.ExpertKind != KindNVFP4 && lw.ExpertKind != KindGGML {
			return
		}
		gl := C.GPUCoreLayer{
			phys:          C.int(phys),
			expert_kind:   C.int(lw.ExpertKind),
			w13_ggml_type: C.int(lw.Experts[0].W13.GGMLType()),
			w2_ggml_type:  C.int(lw.Experts[0].W2.GGMLType()),
		}
		if aw.IsSWA {
			gl.is_swa = 1
		}
		if len(aw.RelProj) > 0 && t.DRel > 0 {
			gl.rel_limit = C.int(len(aw.RelProj) / t.DRel)
		}

		// Upload 1D weights
		if len(lw.AttnResQuery) > 0 {
			gl.attn_res_q_buf = uploadF32Slice2D(lw.AttnResQuery, &st.ownedBufs)
			gl.attn_res_nq = C.int(len(lw.AttnResQuery))
		}
		gl.mlp_res_q_buf = uploadF32Shared(lw.MLPResQuery, &st.ownedBufs)
		gl.msg_q_buf = uploadF32Slice2D(lw.MsgQueries[:], &st.ownedBufs)
		if aw.IsSWA {
			gl.norm_buf = uploadF32Shared(aw.Norm, &st.ownedBufs)
		} else {
			gl.q_norm_buf = uploadF32Shared(aw.QNorm, &st.ownedBufs)
			gl.k_norm_buf = uploadF32Shared(aw.KNorm, &st.ownedBufs)
			gl.v_norm_buf = uploadF32Shared(aw.VNorm, &st.ownedBufs)
		}
		gl.q_clip_buf = uploadF32Shared(aw.QClip, &st.ownedBufs)
		gl.rel_clip_buf = uploadF32Shared(aw.RelClip, &st.ownedBufs)
		gl.rel_proj_buf = uploadF32Shared(aw.RelProj, &st.ownedBufs)
		gl.k_conv_w_buf = uploadF32Shared(aw.KConvW, &st.ownedBufs)
		gl.v_conv_w_buf = uploadF32Shared(aw.VConvW, &st.ownedBufs)
		gl.attn_conv_w_buf = uploadF32Shared(aw.AttnConvW, &st.ownedBufs)
		gl.mlp_norm_buf = uploadF32Shared(lw.MLPNorm, &st.ownedBufs)
		gl.mlp_conv_w_buf = uploadF32Shared(lw.MLPConvW, &st.ownedBufs)
		gl.router_bias_buf = uploadF32Shared(lw.RouterBias, &st.ownedBufs)

		var ok bool
		if gl.q_packed, ok = makeMatRef(aw.QPacked); !ok {
			return
		}
		if gl.k_packed, ok = makeMatRef(aw.KPacked); !ok {
			return
		}
		if gl.v_packed, ok = makeMatRef(aw.VPacked); !ok {
			return
		}
		if gl.wo, ok = makeMatRef(aw.WO); !ok {
			return
		}
		if gl.router, ok = makeMatRef(lw.Router); !ok {
			return
		}
		for ci := 0; ci < 4; ci++ {
			if lw.Controllers[ci] == nil {
				return
			}
			if gl.ctrl_down[ci], ok = makeMatRef(lw.Controllers[ci].Down); !ok {
				return
			}
			if gl.ctrl_gain[ci], ok = makeMatRef(lw.Controllers[ci].Gain); !ok {
				return
			}
			if gl.ctrl_forget[ci], ok = makeMatRef(lw.Controllers[ci].Forget); !ok {
				return
			}
		}

		// Build GPUExpertDesc table with Metal 3 gpuAddress pointers
		descBytes := len(lw.Experts) * int(unsafe.Sizeof(C.GPUExpertDesc{}))
		etbl := allocSharedBuf(descBytes)
		if !etbl.IsMetal() {
			return
		}
		st.ownedBufs = append(st.ownedBufs, etbl)
		descs := unsafe.Slice((*C.GPUExpertDesc)(unsafe.Pointer(&etbl.data[0])), len(lw.Experts))
		for eid, ep := range lw.Experts {
			w13r, ok1 := makeMatRef(ep.W13)
			w2r, ok2 := makeMatRef(ep.W2)
			if !ok1 || !ok2 {
				return
			}
			descs[eid] = C.GPUExpertDesc{
				w13_raw: C.metal_buf_gpu_addr(w13r.raw_buf),
				w13_sc:  C.metal_buf_gpu_addr(w13r.scale_buf),
				w2_raw:  C.metal_buf_gpu_addr(w2r.raw_buf),
				w2_sc:   C.metal_buf_gpu_addr(w2r.scale_buf),
				w13_gs:  w13r.global_scale,
				w2_gs:   w2r.global_scale,
			}
			st.resHandles = append(st.resHandles, w13r.raw_buf, w2r.raw_buf)
			if w13r.scale_buf != nil {
				st.resHandles = append(st.resHandles, w13r.scale_buf)
			}
			if w2r.scale_buf != nil {
				st.resHandles = append(st.resHandles, w2r.scale_buf)
			}
		}
		gl.expert_table_buf = etbl.handle
		st.layers[li] = gl
		for pass := 0; pass < l.NumPasses; pass++ {
			slot := phys
			if pass > 0 {
				slot = t.Layers + (pass-1)*nCore + li
			}
			lc := m.caches[slot]
			ac := lc.Attn
			st.slots[pass*nCore+li].k_conv_hist = ac.KConv.histBuf.handle
			st.slots[pass*nCore+li].v_conv_hist = ac.VConv.histBuf.handle
			st.slots[pass*nCore+li].attn_conv_hist = ac.AttnConv.histBuf.handle
			st.slots[pass*nCore+li].mlp_conv_hist = lc.MLPConv.histBuf.handle
		}
	}

	st.ready = true
	m.gpuCore = st
}

func (m *Model) runGPUCorePasses(cur []float32, blocks [][]float32, pos int, tau float32, cap23, cap41 []float32) ([]float32, [][]float32, bool) {
	st := m.gpuCore
	if st == nil || !st.ready {
		return nil, nil, false
	}
	t := m.c.Text
	l := t.Loop
	nCore := l.CoreEnd - l.CoreStart

	// Refresh slot KV & Conv handles (Global KV caches may grow dynamically).
	for pass := 0; pass < l.NumPasses; pass++ {
		for li := 0; li < nCore; li++ {
			ip := l.CoreStart + li
			slot := ip
			if pass > 0 {
				slot = t.Layers + (pass-1)*nCore + li
			}
			lc := m.caches[slot]
			ac := lc.Attn
			if ac.KVQ4Bytes > 0 {
				ac.EnsureQ4Cap(pos)
			} else if !ac.IsSWA {
				ac.EnsureBF16Cap(pos)
			}
			ac.Len = pos + 1

			var kBuf, vBuf *SharedBuf
			isQ4 := C.int(0)
			if ac.KVQ4Bytes > 0 {
				kBuf, vBuf = ac.kq4Buf, ac.vq4Buf
				isQ4 = 1
			} else {
				kBuf, vBuf = ac.kBuf, ac.vBuf
			}
			if !kBuf.IsMetal() || !vBuf.IsMetal() ||
				!ac.KConv.histBuf.IsMetal() || !ac.VConv.histBuf.IsMetal() ||
				!ac.AttnConv.histBuf.IsMetal() || !lc.MLPConv.histBuf.IsMetal() {
				return nil, nil, false
			}
			st.slots[pass*nCore+li] = C.GPUCoreSlot{
				k_conv_hist:    ac.KConv.histBuf.handle,
				v_conv_hist:    ac.VConv.histBuf.handle,
				attn_conv_hist: ac.AttnConv.histBuf.handle,
				mlp_conv_hist:  lc.MLPConv.histBuf.handle,
				kv_k_buf:       kBuf.handle,
				kv_v_buf:       vBuf.handle,
				is_q4:          isQ4,
				kv_q4_bytes:    C.int(ac.KVQ4Bytes),
			}
		}
	}

	for pass := 0; pass < l.NumPasses; pass++ {
		for li := 0; li < nCore; li++ {
			slot := l.CoreStart + li
			if pass > 0 {
				slot = t.Layers + (pass-1)*nCore + li
			}
			ac := m.caches[slot].Attn
			if ac.KVQ4Bytes > 0 {
				ac.EnsureQ4Cap(pos)
				st.slots[pass*nCore+li].kv_k_buf = ac.kq4Buf.handle
				st.slots[pass*nCore+li].kv_v_buf = ac.vq4Buf.handle
			} else if !ac.IsSWA {
				ac.EnsureBF16Cap(pos)
				st.slots[pass*nCore+li].kv_k_buf = ac.kBuf.handle
				st.slots[pass*nCore+li].kv_v_buf = ac.vBuf.handle
			}
			ac.Len = pos + 1
		}
	}

	dim := t.HiddenSize
	var preludeFlat []float32
	var preludePtr *C.float
	if len(blocks) > 0 {
		preludeFlat = make([]float32, len(blocks)*dim)
		for i, b := range blocks {
			copy(preludeFlat[i*dim:(i+1)*dim], b)
		}
		preludePtr = (*C.float)(unsafe.Pointer(&preludeFlat[0]))
	}
	curOut := make([]float32, dim)
	blocksFlat := make([]float32, 16*dim)
	var outNBlocks C.int
	var resPtr *unsafe.Pointer
	if len(st.resHandles) > 0 {
		resPtr = &st.resHandles[0]
	}

	var cap23Ptr, cap41Ptr *C.float
	if len(cap23) == dim {
		cap23Ptr = (*C.float)(unsafe.Pointer(&cap23[0]))
	}
	if len(cap41) == dim {
		cap41Ptr = (*C.float)(unsafe.Pointer(&cap41[0]))
	}
	ok := C.metal_core_run_passes(
		&st.cfg,
		&st.layers[0],
		&st.slots[0],
		resPtr,
		C.int(len(st.resHandles)),
		(*C.float)(unsafe.Pointer(&cur[0])),
		preludePtr,
		C.int(len(blocks)),
		C.int(pos),
		C.float(tau),
		(*C.float)(unsafe.Pointer(&curOut[0])),
		(*C.float)(unsafe.Pointer(&blocksFlat[0])),
		&outNBlocks,
		cap23Ptr,
		cap41Ptr,
	)
	if ok == 0 {
		return nil, nil, false
	}
	nb := int(outNBlocks)
	outBlocks := make([][]float32, nb)
	for i := 0; i < nb; i++ {
		outBlocks[i] = blocksFlat[i*dim : (i+1)*dim]
	}
	return curOut, outBlocks, true
}

func (m *Model) runGPUOuterPass(startLayer, endLayer int, cur []float32, blocks [][]float32, pos int, tau float32) ([]float32, [][]float32, bool) {
	st := m.gpuCore
	if st == nil || !st.ready || startLayer < 0 || endLayer > len(st.outerLayers) || startLayer >= endLayer {
		return nil, nil, false
	}
	for phys := startLayer; phys < endLayer; phys++ {
		if !st.outerFusedReady[phys] {
			return nil, nil, false
		}
	}
	for phys := startLayer; phys < endLayer; phys++ {
		ac := m.caches[phys].Attn
		if ac.KVQ4Bytes > 0 {
			ac.EnsureQ4Cap(pos)
			st.outerSlots[phys].kv_k_buf = ac.kq4Buf.handle
			st.outerSlots[phys].kv_v_buf = ac.vq4Buf.handle
		} else if !ac.IsSWA {
			ac.EnsureBF16Cap(pos)
			st.outerSlots[phys].kv_k_buf = ac.kBuf.handle
			st.outerSlots[phys].kv_v_buf = ac.vBuf.handle
		}
		ac.Len = pos + 1
	}
	dim := m.c.Text.HiddenSize
	var blocksPtr *C.float
	if len(blocks) > 0 {
		flat := make([]float32, len(blocks)*dim)
		for i, b := range blocks {
			copy(flat[i*dim:(i+1)*dim], b)
		}
		blocksPtr = (*C.float)(unsafe.Pointer(&flat[0]))
	}
	curOut := make([]float32, dim)
	blocksFlat := make([]float32, 16*dim)
	var outNBlocks C.int
	var resPtr *unsafe.Pointer
	if len(st.resHandles) > 0 {
		resPtr = &st.resHandles[0]
	}
	nLayers := endLayer - startLayer
	ok := C.metal_core_run_linear_layers(
		&st.cfg,
		&st.outerLayers[startLayer],
		&st.outerSlots[startLayer],
		C.int(nLayers),
		resPtr,
		C.int(len(st.resHandles)),
		(*C.float)(unsafe.Pointer(&cur[0])),
		blocksPtr,
		C.int(len(blocks)),
		C.int(pos),
		C.float(tau),
		(*C.float)(unsafe.Pointer(&curOut[0])),
		(*C.float)(unsafe.Pointer(&blocksFlat[0])),
		&outNBlocks,
	)
	if ok == 0 {
		return nil, nil, false
	}
	nb := int(outNBlocks)
	outBlocks := make([][]float32, nb)
	for i := 0; i < nb; i++ {
		outBlocks[i] = blocksFlat[i*dim : (i+1)*dim]
	}
	return curOut, outBlocks, true
}

// runGPUCoreBatchLayer runs one core layer for B tokens with the fused decode
// encoders. MoE is grouped across tokens. blockss grows in place when the
// layer pushes a residual block. Returned curs are new slices.
func (m *Model) runGPUCoreBatchLayer(pass, li, slot int, curs [][]float32, blockss [][][]float32, banks [][][]float32, bankOuts [][]float32, startPos int, taus []float32) ([][]float32, error) {
	return m.runGPUBatchLayer(false, pass, m.c.Text.Loop.CoreStart+li, slot, curs, blockss, banks, bankOuts, startPos, taus)
}

func (m *Model) runGPUBatchLayer(isOuter bool, pass, phys, slot int, curs [][]float32, blockss [][][]float32, banks [][][]float32, bankOuts [][]float32, startPos int, taus []float32) ([][]float32, error) {
	st := m.gpuCore
	t := m.c.Text
	var gpuLayer *C.GPUCoreLayer
	if isOuter {
		if st == nil || !st.ready || phys < 0 || phys >= len(st.outerReady) || !st.outerReady[phys] {
			return m.runLayerBatch(slot, phys, curs, blockss, nil, startPos, taus)
		}
		gpuLayer = &st.outerLayers[phys]
	} else {
		li := phys - t.Loop.CoreStart
		if st == nil || !st.ready || li < 0 || li >= len(st.layers) {
			return nil, fmt.Errorf("gpu core batch unavailable")
		}
		gpuLayer = &st.layers[li]
	}
	B := len(curs)
	if B == 0 || B > 128 || len(blockss) != B || len(taus) != B {
		return nil, fmt.Errorf("gpu core batch: bad shape")
	}
	hidden := t.HiddenSize
	kind := m.layers[phys].ExpertKind
	if kind != KindGGML && kind != KindNVFP4 {
		return nil, fmt.Errorf("gpu core batch: layer %d is not ggml or nvfp4", phys)
	}
	nBefore := len(blockss[0])
	for b := 1; b < B; b++ {
		if len(blockss[b]) != nBefore {
			return nil, fmt.Errorf("gpu core batch: uneven blocks")
		}
	}
	if nBefore > 16 {
		return nil, fmt.Errorf("gpu core batch: too many blocks")
	}
	lc := m.caches[slot]
	ac := lc.Attn
	last := startPos + B - 1
	if ac.KVQ4Bytes > 0 {
		ac.EnsureQ4Cap(last)
	} else if !ac.IsSWA {
		ac.EnsureBF16Cap(last)
	}
	ac.Len = last + 1
	var kBuf, vBuf *SharedBuf
	isQ4 := C.int(0)
	if ac.KVQ4Bytes > 0 {
		kBuf, vBuf = ac.kq4Buf, ac.vq4Buf
		isQ4 = 1
	} else {
		kBuf, vBuf = ac.kBuf, ac.vBuf
	}
	if !kBuf.IsMetal() || !vBuf.IsMetal() ||
		!ac.KConv.histBuf.IsMetal() || !ac.VConv.histBuf.IsMetal() ||
		!ac.AttnConv.histBuf.IsMetal() || !lc.MLPConv.histBuf.IsMetal() {
		return nil, fmt.Errorf("gpu core batch: buffers are not metal")
	}
	gs := C.GPUCoreSlot{
		k_conv_hist:    ac.KConv.histBuf.handle,
		v_conv_hist:    ac.VConv.histBuf.handle,
		attn_conv_hist: ac.AttnConv.histBuf.handle,
		mlp_conv_hist:  lc.MLPConv.histBuf.handle,
		kv_k_buf:       kBuf.handle,
		kv_v_buf:       vBuf.handle,
		is_q4:          isQ4,
		kv_q4_bytes:    C.int(ac.KVQ4Bytes),
	}

	const maxBlocks = 16
	flatCur := make([]float32, B*hidden)
	flatBlocks := make([]float32, B*maxBlocks*hidden)
	for b := 0; b < B; b++ {
		if len(curs[b]) != hidden {
			return nil, fmt.Errorf("gpu core batch: hidden mismatch")
		}
		copy(flatCur[b*hidden:(b+1)*hidden], curs[b])
		for i, row := range blockss[b] {
			copy(flatBlocks[(b*maxBlocks+i)*hidden:(b*maxBlocks+i+1)*hidden], row)
		}
	}
	var flatBank, flatBankOut []float32
	nBank := 0
	if pass > 0 {
		if len(banks) != B || len(bankOuts) != B {
			return nil, fmt.Errorf("gpu core batch: missing bank")
		}
		nBank = len(banks[0])
		if nBank > maxBlocks {
			return nil, fmt.Errorf("gpu core batch: bank too large")
		}
		flatBank = make([]float32, B*maxBlocks*hidden)
		flatBankOut = make([]float32, B*hidden)
		for b := 0; b < B; b++ {
			if len(banks[b]) != nBank || len(bankOuts[b]) != hidden {
				return nil, fmt.Errorf("gpu core batch: uneven bank")
			}
			for i, row := range banks[b] {
				copy(flatBank[(b*maxBlocks+i)*hidden:(b*maxBlocks+i+1)*hidden], row)
			}
			copy(flatBankOut[b*hidden:(b+1)*hidden], bankOuts[b])
		}
	}
	kAct := t.ActiveExperts
	normed := make([]float32, B*hidden)
	idBuf := make([]int32, B*kAct)
	wtBuf := make([]float32, B*kAct)
	nb := C.int(nBefore)
	var bankPtr, bankOutPtr *C.float
	if nBank > 0 {
		bankPtr = (*C.float)(unsafe.Pointer(&flatBank[0]))
	}
	if flatBankOut != nil {
		bankOutPtr = (*C.float)(unsafe.Pointer(&flatBankOut[0]))
	}
	var resPtr *unsafe.Pointer
	if len(st.resHandles) > 0 {
		resPtr = &st.resHandles[0]
	}
	tPre := time.Now()
	ok := C.metal_core_pre_moe(
		&st.cfg, gpuLayer, &gs,
		resPtr, C.int(len(st.resHandles)),
		C.int(B), C.int(startPos),
		(*C.float)(unsafe.Pointer(&taus[0])),
		(*C.float)(unsafe.Pointer(&flatCur[0])),
		(*C.float)(unsafe.Pointer(&flatBlocks[0])),
		&nb, bankPtr, C.int(nBank), bankOutPtr,
		(*C.float)(unsafe.Pointer(&normed[0])),
		(*C.int)(unsafe.Pointer(&idBuf[0])),
		(*C.float)(unsafe.Pointer(&wtBuf[0])),
	)
	if ok == 0 {
		return nil, fmt.Errorf("gpu core pre-moe failed (%d)", int(C.metal_core_batch_fail()))
	}
	m.Prof.CorePre += time.Since(tPre)
	if int(nb) == nBefore+1 {
		for b := 0; b < B; b++ {
			row := make([]float32, hidden)
			copy(row, flatBlocks[(b*maxBlocks+nBefore)*hidden:(b*maxBlocks+nBefore+1)*hidden])
			blockss[b] = append(blockss[b], row)
		}
	} else if int(nb) != nBefore {
		return nil, fmt.Errorf("gpu core batch: block count %d -> %d", nBefore, int(nb))
	}

	// Batched MoE: group tokens by expert and run the multi-token kernels, then
	// apply the MLP short-conv residual via metal_core_post_moe.
	lw := m.layers[phys]
	normedRows := make([][]float32, B)
	tokIDs := make([][]int, B)
	tokWts := make([][]float32, B)
	for b := 0; b < B; b++ {
		normedRows[b] = normed[b*hidden : (b+1)*hidden]
		ids := make([]int, kAct)
		wts := make([]float32, kAct)
		for j := 0; j < kAct; j++ {
			ids[j] = int(idBuf[b*kAct+j])
			wts[j] = wtBuf[b*kAct+j]
		}
		tokIDs[b] = ids
		tokWts[b] = wts
	}

	groups := make([][]int, t.Experts)
	groupsWt := make([][]float32, t.Experts)
	for b := 0; b < B; b++ {
		for j, eid := range tokIDs[b] {
			groups[eid] = append(groups[eid], b)
			groupsWt[eid] = append(groupsWt[eid], tokWts[b][j])
		}
	}
	var activeEids []int
	for eid, refs := range groups {
		if len(refs) > 0 {
			activeEids = append(activeEids, eid)
		}
	}
	items := make([]verifyExpInput, len(activeEids))
	var streamed []StreamedExpert
	if isOuter {
		streamed = make([]StreamedExpert, len(activeEids))
		var wg sync.WaitGroup
		var mu sync.Mutex
		var firstErr error
		sem := make(chan struct{}, 8)
		for ai, eid := range activeEids {
			ep := lw.Experts[eid]
			it := verifyExpInput{ep: ep, tokIdx: groups[eid], wts: groupsWt[eid]}
			m.Prof.OuterTotal += len(it.tokIdx)
			if ep.W13.IsPinned() && ep.W2.IsPinned() {
				m.Prof.OuterHits += len(it.tokIdx)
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
		if firstErr != nil {
			releaseStreamed(streamed)
			return nil, firstErr
		}
	} else {
		for ai, eid := range activeEids {
			items[ai] = verifyExpInput{ep: lw.Experts[eid], tokIdx: groups[eid], wts: groupsWt[eid]}
		}
	}
	itemAt := make([]int, t.Experts)
	for i := range itemAt {
		itemAt[i] = -1
	}
	for ai, eid := range activeEids {
		itemAt[eid] = ai
	}
	tokPos := make([][]int, B)
	for b := 0; b < B; b++ {
		pos := make([]int, kAct)
		for j, eid := range tokIDs[b] {
			pos[j] = itemAt[eid]
		}
		tokPos[b] = pos
	}

	moeOuts := make([][]float32, B)
	for b := 0; b < B; b++ {
		moeOuts[b] = make([]float32, hidden)
	}
	tMoe := time.Now()
	ran := false
	if kind == KindNVFP4 {
		ran = metalRunMoENVFP4(items, normedRows, moeOuts, tokPos, tokWts, hidden, int(st.cfg.inter), float32(st.cfg.gate_beta), float32(st.cfg.up_beta))
	} else {
		ran = metalRunMoEGGUF(items, normedRows, moeOuts, tokPos, tokWts, hidden, int(st.cfg.inter), float32(st.cfg.gate_beta), float32(st.cfg.up_beta))
	}
	if !ran {
		if isOuter {
			releaseStreamed(streamed)
		}
		return nil, fmt.Errorf("gpu core batch: moe failed")
	}
	if isOuter && m.expertCache != nil {
		m.expertCache.RecordWithData(phys, activeEids, lw.Experts, streamed, 1.0)
	} else if isOuter {
		releaseStreamed(streamed)
	}
	m.Prof.CoreMoe += time.Since(tMoe)
	moeFlat := make([]float32, B*hidden)
	for b := 0; b < B; b++ {
		copy(moeFlat[b*hidden:(b+1)*hidden], moeOuts[b])
	}
	tPost := time.Now()
	if C.metal_core_post_moe(&st.cfg, gpuLayer.mlp_conv_w_buf, gs.mlp_conv_hist, C.int(B),
		(*C.float)(unsafe.Pointer(&flatCur[0])), (*C.float)(unsafe.Pointer(&moeFlat[0]))) == 0 {
		return nil, fmt.Errorf("gpu core post-moe failed (%d)", int(C.metal_core_batch_fail()))
	}
	m.Prof.CorePost += time.Since(tPost)

	outs := make([][]float32, B)
	for b := 0; b < B; b++ {
		row := make([]float32, hidden)
		copy(row, flatCur[b*hidden:(b+1)*hidden])
		outs[b] = row
	}
	return outs, nil
}

func (m *Model) gpuPipeBegin(curs [][]float32, blockss [][][]float32) error {
	st := m.gpuCore
	if st == nil || !st.ready {
		return fmt.Errorf("gpu pipe: not initialized")
	}
	B := len(curs)
	if B <= 0 || B > 1024 {
		return fmt.Errorf("gpu pipe: invalid batch %d", B)
	}
	hidden := m.c.Text.HiddenSize
	nBefore := len(blockss[0])
	if nBefore > 16 {
		return fmt.Errorf("gpu pipe: too many blocks %d", nBefore)
	}
	flatCur := make([]float32, B*hidden)
	var flatBlocks []float32
	var blkPtr *C.float
	if nBefore > 0 {
		flatBlocks = make([]float32, B*16*hidden)
		for b := 0; b < B; b++ {
			for i, row := range blockss[b] {
				copy(flatBlocks[(b*16+i)*hidden:(b*16+i+1)*hidden], row)
			}
		}
		blkPtr = (*C.float)(unsafe.Pointer(&flatBlocks[0]))
	}
	for b := 0; b < B; b++ {
		copy(flatCur[b*hidden:(b+1)*hidden], curs[b])
	}
	if C.metal_core_pipe_begin(&st.cfg, C.int(B), (*C.float)(unsafe.Pointer(&flatCur[0])), C.int(nBefore), blkPtr) == 0 {
		return fmt.Errorf("gpu pipe begin failed")
	}
	return nil
}

func (m *Model) gpuPipeSavePrelude() {
	C.metal_core_pipe_save_prelude()
}

func (m *Model) gpuPipeNextPass(pushBank bool) {
	pb := C.int(0)
	if pushBank {
		pb = 1
	}
	C.metal_core_pipe_next_pass(pb)
}

func (m *Model) gpuPipeEnd(B int) ([][]float32, [][]float32, error) {
	curs, allBlocks, err := m.gpuPipeEndAll(B)
	if err != nil {
		return nil, nil, err
	}
	return curs, allBlocks[B-1], nil
}

func (m *Model) gpuPipeEndAll(B int) ([][]float32, [][][]float32, error) {
	hidden := m.c.Text.HiddenSize
	flatCur := make([]float32, B*hidden)
	flatBlocks := make([]float32, B*16*hidden)
	var outN C.int
	C.metal_core_pipe_end((*C.float)(unsafe.Pointer(&flatCur[0])), &outN, (*C.float)(unsafe.Pointer(&flatBlocks[0])))
	curs := make([][]float32, B)
	nBlk := int(outN)
	allBlocks := make([][][]float32, B)
	for b := 0; b < B; b++ {
		row := make([]float32, hidden)
		copy(row, flatCur[b*hidden:(b+1)*hidden])
		curs[b] = row
		blks := make([][]float32, nBlk)
		for i := 0; i < nBlk; i++ {
			brow := make([]float32, hidden)
			copy(brow, flatBlocks[(b*16+i)*hidden:(b*16+i+1)*hidden])
			blks[i] = brow
		}
		allBlocks[b] = blks
	}
	return curs, allBlocks, nil
}

func (m *Model) runGPUPipeLayer(isOuter bool, pass, phys, slot int, B int, startPos int, taus []float32) error {
	st := m.gpuCore
	if st == nil || !st.ready {
		return fmt.Errorf("gpu pipe: not initialized")
	}
	var gpuLayer *C.GPUCoreLayer
	if isOuter {
		if phys < 0 || phys >= len(st.outerLayers) || !st.outerReady[phys] {
			return fmt.Errorf("gpu pipe: outer layer %d not ready", phys)
		}
		gpuLayer = &st.outerLayers[phys]
	} else {
		li := phys - m.c.Text.Loop.CoreStart
		if li < 0 || li >= len(st.layers) {
			return fmt.Errorf("gpu pipe: core layer %d out of range", phys)
		}
		gpuLayer = &st.layers[li]
	}
	t := m.c.Text
	hidden := t.HiddenSize
	kind := m.layers[phys].ExpertKind
	if kind != KindGGML && kind != KindNVFP4 {
		return fmt.Errorf("gpu pipe: layer %d unsupported kind", phys)
	}
	lc := m.caches[slot]
	ac := lc.Attn
	last := startPos + B - 1
	if ac.KVQ4Bytes > 0 {
		ac.EnsureQ4Cap(last)
	} else if !ac.IsSWA {
		ac.EnsureBF16Cap(last)
	}
	ac.Len = last + 1
	var kBuf, vBuf *SharedBuf
	isQ4 := C.int(0)
	if ac.KVQ4Bytes > 0 {
		kBuf, vBuf = ac.kq4Buf, ac.vq4Buf
		isQ4 = 1
	} else {
		kBuf, vBuf = ac.kBuf, ac.vBuf
	}
	if !kBuf.IsMetal() || !vBuf.IsMetal() ||
		!ac.KConv.histBuf.IsMetal() || !ac.VConv.histBuf.IsMetal() ||
		!ac.AttnConv.histBuf.IsMetal() || !lc.MLPConv.histBuf.IsMetal() {
		return fmt.Errorf("gpu pipe: buffers are not metal")
	}
	gs := C.GPUCoreSlot{
		k_conv_hist:    ac.KConv.histBuf.handle,
		v_conv_hist:    ac.VConv.histBuf.handle,
		attn_conv_hist: ac.AttnConv.histBuf.handle,
		mlp_conv_hist:  lc.MLPConv.histBuf.handle,
		kv_k_buf:       kBuf.handle,
		kv_v_buf:       vBuf.handle,
		is_q4:          isQ4,
		kv_q4_bytes:    C.int(ac.KVQ4Bytes),
	}

	kAct := t.ActiveExperts
	idBuf := make([]int32, B*kAct)
	wtBuf := make([]float32, B*kAct)
	hasMsg := C.int(0)
	if pass > 0 {
		hasMsg = 1
	}
	tPre := time.Now()
	if C.metal_core_pipe_pre_moe(&st.cfg, gpuLayer, &gs, C.int(B), C.int(startPos),
		(*C.float)(unsafe.Pointer(&taus[0])), hasMsg,
		(*C.int)(unsafe.Pointer(&idBuf[0])), (*C.float)(unsafe.Pointer(&wtBuf[0]))) == 0 {
		return fmt.Errorf("gpu pipe pre-moe failed (%d)", int(C.metal_core_batch_fail()))
	}
	m.Prof.CorePre += time.Since(tPre)

	lw := m.layers[phys]
	groups := make([][]int, t.Experts)
	groupsWt := make([][]float32, t.Experts)
	for b := 0; b < B; b++ {
		for j := 0; j < kAct; j++ {
			eid := int(idBuf[b*kAct+j])
			groups[eid] = append(groups[eid], b)
			groupsWt[eid] = append(groupsWt[eid], wtBuf[b*kAct+j])
		}
	}
	var activeEids []int
	for eid, refs := range groups {
		if len(refs) > 0 {
			activeEids = append(activeEids, eid)
		}
	}
	items := make([]verifyExpInput, len(activeEids))
	var streamed []StreamedExpert
	if isOuter {
		streamed = make([]StreamedExpert, len(activeEids))
		var wg sync.WaitGroup
		var mu sync.Mutex
		var firstErr error
		sem := make(chan struct{}, 8)
		for ai, eid := range activeEids {
			ep := lw.Experts[eid]
			it := verifyExpInput{ep: ep, tokIdx: groups[eid], wts: groupsWt[eid]}
			m.Prof.OuterTotal += len(it.tokIdx)
			if ep.W13.IsPinned() && ep.W2.IsPinned() {
				m.Prof.OuterHits += len(it.tokIdx)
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
		if firstErr != nil {
			releaseStreamed(streamed)
			return firstErr
		}
	} else {
		for ai, eid := range activeEids {
			items[ai] = verifyExpInput{ep: lw.Experts[eid], tokIdx: groups[eid], wts: groupsWt[eid]}
		}
	}
	itemAt := make([]int, t.Experts)
	for i := range itemAt {
		itemAt[i] = -1
	}
	for ai, eid := range activeEids {
		itemAt[eid] = ai
	}
	flatPos := make([]C.int, B*kAct)
	flatWt := make([]C.float, B*kAct)
	for b := 0; b < B; b++ {
		for j := 0; j < kAct; j++ {
			eid := int(idBuf[b*kAct+j])
			flatPos[b*kAct+j] = C.int(itemAt[eid])
			flatWt[b*kAct+j] = C.float(wtBuf[b*kAct+j])
		}
	}

	tMoe := time.Now()
	fusedOK := false
	if kind == KindGGML {
		if cexp, ok := buildMetalGGUFExperts(items, B); ok {
			if C.metal_core_pipe_run_moe_post(&st.cfg, gpuLayer.mlp_conv_w_buf, gs.mlp_conv_hist,
				&cexp[0], C.int(len(items)), C.int(B), &flatPos[0], &flatWt[0]) != 0 {
				fusedOK = true
			}
			C.free(unsafe.Pointer(cexp))
		}
	}
	if !fusedOK {
		var normPtr, moePtr *C.float
		C.metal_core_pipe_ptrs(nil, nil, nil, nil, nil, &normPtr, &moePtr)
		normFlat := unsafe.Slice((*float32)(unsafe.Pointer(normPtr)), B*hidden)
		moeFlat := unsafe.Slice((*float32)(unsafe.Pointer(moePtr)), B*hidden)
		normedRows := make([][]float32, B)
		moeOuts := make([][]float32, B)
		tokPos := make([][]int, B)
		tokWts := make([][]float32, B)
		for b := 0; b < B; b++ {
			normedRows[b] = normFlat[b*hidden : (b+1)*hidden]
			moeOuts[b] = moeFlat[b*hidden : (b+1)*hidden]
			tp := make([]int, kAct)
			tw := make([]float32, kAct)
			for j := 0; j < kAct; j++ {
				tp[j] = int(flatPos[b*kAct+j])
				tw[j] = float32(flatWt[b*kAct+j])
			}
			tokPos[b] = tp
			tokWts[b] = tw
		}
		var ran bool
		if kind == KindNVFP4 {
			ran = metalRunMoENVFP4(items, normedRows, moeOuts, tokPos, tokWts, hidden, int(st.cfg.inter), float32(st.cfg.gate_beta), float32(st.cfg.up_beta))
		} else {
			ran = metalRunMoEGGUF(items, normedRows, moeOuts, tokPos, tokWts, hidden, int(st.cfg.inter), float32(st.cfg.gate_beta), float32(st.cfg.up_beta))
		}
		if !ran {
			if isOuter {
				releaseStreamed(streamed)
			}
			return fmt.Errorf("gpu pipe: moe failed")
		}
		if C.metal_core_pipe_post_moe(&st.cfg, gpuLayer.mlp_conv_w_buf, gs.mlp_conv_hist, C.int(B)) == 0 {
			if isOuter {
				releaseStreamed(streamed)
			}
			return fmt.Errorf("gpu pipe post-moe failed (%d)", int(C.metal_core_batch_fail()))
		}
	}
	if isOuter && m.expertCache != nil {
		m.expertCache.RecordWithData(phys, activeEids, lw.Experts, streamed, 1.0)
	} else if isOuter {
		releaseStreamed(streamed)
	}
	m.Prof.CoreMoe += time.Since(tMoe)
	return nil
}

func (m *Model) runGPUPipeCorePass(pass, B, startPos int, taus []float32) bool {
	st := m.gpuCore
	if st == nil || !st.ready || len(st.layers) == 0 {
		fmt.Printf("DEBUG corePass nil/ready=%v len=%d\n", st != nil && st.ready, len(st.layers))
		return false
	}
	l := m.c.Text.Loop
	nCore := l.CoreEnd - l.CoreStart
	if len(st.layers) != nCore || m.layers[l.CoreStart].ExpertKind != KindGGML {
		return false
	}
	last := startPos + B - 1
	for li := 0; li < nCore; li++ {
		slot := l.CoreStart + li
		if pass > 0 {
			slot = m.c.Text.Layers + (pass-1)*nCore + li
		}
		lc := m.caches[slot]
		ac := lc.Attn
		if ac.KVQ4Bytes > 0 {
			ac.EnsureQ4Cap(last)
			st.slots[pass*nCore+li].kv_k_buf = ac.kq4Buf.handle
			st.slots[pass*nCore+li].kv_v_buf = ac.vq4Buf.handle
			st.slots[pass*nCore+li].is_q4 = 1
			st.slots[pass*nCore+li].kv_q4_bytes = C.int(ac.KVQ4Bytes)
		} else {
			if !ac.IsSWA {
				ac.EnsureBF16Cap(last)
			}
			st.slots[pass*nCore+li].kv_k_buf = ac.kBuf.handle
			st.slots[pass*nCore+li].kv_v_buf = ac.vBuf.handle
			st.slots[pass*nCore+li].is_q4 = 0
		}
		ac.Len = last + 1
	}
	var resPtr *unsafe.Pointer
	if len(st.resHandles) > 0 {
		resPtr = &st.resHandles[0]
	}
	hasMsg := C.int(0)
	if pass > 0 {
		hasMsg = 1
	}
	ok := C.metal_core_pipe_run_layers(
		&st.cfg, &st.layers[0], &st.slots[pass*nCore], C.int(nCore),
		resPtr, C.int(len(st.resHandles)),
		C.int(B), C.int(startPos), (*C.float)(unsafe.Pointer(&taus[0])), hasMsg,
	)
	return ok != 0
}

func (m *Model) runGPUPipeOuterPass(startLayer, endLayer, B, startPos int, taus []float32) bool {
	st := m.gpuCore
	if st == nil || !st.ready || startLayer < 0 || endLayer > len(st.outerLayers) || startLayer >= endLayer {
		return false
	}
	for phys := startLayer; phys < endLayer; phys++ {
		if !st.outerFusedReady[phys] || m.layers[phys].ExpertKind != KindGGML {
			return false
		}
	}
	last := startPos + B - 1
	for phys := startLayer; phys < endLayer; phys++ {
		ac := m.caches[phys].Attn
		if ac.KVQ4Bytes > 0 {
			ac.EnsureQ4Cap(last)
			st.outerSlots[phys].kv_k_buf = ac.kq4Buf.handle
			st.outerSlots[phys].kv_v_buf = ac.vq4Buf.handle
			st.outerSlots[phys].is_q4 = 1
			st.outerSlots[phys].kv_q4_bytes = C.int(ac.KVQ4Bytes)
		} else {
			if !ac.IsSWA {
				ac.EnsureBF16Cap(last)
			}
			st.outerSlots[phys].kv_k_buf = ac.kBuf.handle
			st.outerSlots[phys].kv_v_buf = ac.vBuf.handle
			st.outerSlots[phys].is_q4 = 0
		}
		ac.Len = last + 1
	}
	var resPtr *unsafe.Pointer
	if len(st.resHandles) > 0 {
		resPtr = &st.resHandles[0]
	}
	return C.metal_core_pipe_run_layers(
		&st.cfg, &st.outerLayers[startLayer], &st.outerSlots[startLayer], C.int(endLayer-startLayer),
		resPtr, C.int(len(st.resHandles)),
		C.int(B), C.int(startPos), (*C.float)(unsafe.Pointer(&taus[0])), 0,
	) != 0
}

func (m *Model) runGPUOuterAttnRouter(slot, phys int, cur []float32, blocks *[][]float32, pos int, tau float32,
	ffnInpOut, normedOut []float32) ([]int, []float32, bool) {
	st := m.gpuCore
	if st == nil || !st.ready || phys >= len(st.outerReady) || !st.outerReady[phys] {
		return nil, nil, false
	}
	t := m.c.Text
	lc := m.caches[slot]
	ac := lc.Attn
	if ac.KVQ4Bytes > 0 {
		ac.EnsureQ4Cap(pos)
	} else if !ac.IsSWA {
		ac.EnsureBF16Cap(pos)
	}
	ac.Len = pos + 1

	var kBuf, vBuf *SharedBuf
	isQ4 := C.int(0)
	if ac.KVQ4Bytes > 0 {
		kBuf, vBuf = ac.kq4Buf, ac.vq4Buf
		isQ4 = 1
	} else {
		kBuf, vBuf = ac.kBuf, ac.vBuf
	}
	if !kBuf.IsMetal() || !vBuf.IsMetal() ||
		!ac.KConv.histBuf.IsMetal() || !ac.VConv.histBuf.IsMetal() ||
		!ac.AttnConv.histBuf.IsMetal() {
		return nil, nil, false
	}
	gs := C.GPUCoreSlot{
		k_conv_hist:    ac.KConv.histBuf.handle,
		v_conv_hist:    ac.VConv.histBuf.handle,
		attn_conv_hist: ac.AttnConv.histBuf.handle,
		mlp_conv_hist:  lc.MLPConv.histBuf.handle,
		kv_k_buf:       kBuf.handle,
		kv_v_buf:       vBuf.handle,
		is_q4:          isQ4,
		kv_q4_bytes:    C.int(ac.KVQ4Bytes),
	}

	dim := t.HiddenSize
	var blocksPtr *C.float
	nb := len(*blocks)
	if nb > 0 {
		flat := make([]float32, nb*dim)
		for i, b := range *blocks {
			copy(flat[i*dim:(i+1)*dim], b)
		}
		blocksPtr = (*C.float)(unsafe.Pointer(&flat[0]))
	}
	var pushed []float32
	var pushedPtr *C.float
	if phys%t.AttnResBlockSize == 0 {
		pushed = make([]float32, dim)
		pushedPtr = (*C.float)(unsafe.Pointer(&pushed[0]))
	}
	cids := make([]C.int, t.ActiveExperts)
	weights := make([]float32, t.ActiveExperts)

	ok := C.metal_outer_attn_router(
		&st.cfg,
		&st.outerLayers[phys],
		&gs,
		(*C.float)(unsafe.Pointer(&cur[0])),
		blocksPtr,
		C.int(nb),
		C.int(pos),
		C.float(tau),
		(*C.float)(unsafe.Pointer(&ffnInpOut[0])),
		(*C.float)(unsafe.Pointer(&normedOut[0])),
		pushedPtr,
		&cids[0],
		(*C.float)(unsafe.Pointer(&weights[0])),
	)
	if ok == 0 {
		return nil, nil, false
	}
	if pushed != nil {
		*blocks = append(*blocks, pushed)
	}
	ids := make([]int, t.ActiveExperts)
	for i, id := range cids {
		ids[i] = int(id)
	}
	return ids, weights, true
}
