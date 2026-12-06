//go:build !arm64 || !cgo

package inkling2

import (
	"encoding/binary"
	"math"
)

func packedMatTriple(kind int, globalScale float32, raw, scales []byte, cols int, x, out, x2, out2, x3, out3 []float32) {
	stride := cols * 4
	switch kind {
	case 1:
		stride = cols * 2
	case 2:
		stride = cols / 2
	case 3:
		stride = cols
	}
	sc := 0
	if kind == 2 {
		sc = (cols + 15) / 16
	} else if kind == 3 {
		sc = (cols + 31) / 32
	} else if kind == 4 {
		sc = ((cols + 31) / 32) * 2
	}
	for r := range out {
		w := raw[r*stride : (r+1)*stride]
		var s []byte
		if kind >= 2 {
			s = scales[r*sc : (r+1)*sc]
		}
		var sum, sum2, sum3 float32
		for j := 0; j < cols; j++ {
			var wt float32
			switch kind {
			case 0:
				wt = math.Float32frombits(binary.LittleEndian.Uint32(w[j*4:]))
			case 1:
				wt = math.Float32frombits(uint32(binary.LittleEndian.Uint16(w[j*2:])) << 16)
			case 2:
				wt = e2m1[(w[j/2]>>uint((j&1)*4))&15] * fp8Values[s[j/16]]
			case 3:
				wt = fp8Values[w[j]] * ue8m0Values[s[j/32]]
			case 4:
				sc := f16ToFloat32(uint16(s[(j/32)*2]) | uint16(s[(j/32)*2+1])<<8)
				wt = float32(int8(w[j])) * sc
			}
			sum += wt * x[j]
			if len(x2) > 0 {
				sum2 += wt * x2[j]
			}
			if len(x3) > 0 {
				sum3 += wt * x3[j]
			}
		}
		if kind == 2 {
			sum *= globalScale
			sum2 *= globalScale
			sum3 *= globalScale
		}
		out[r] = sum
		if len(out2) > 0 {
			out2[r] = sum2
		}
		if len(out3) > 0 {
			out3[r] = sum3
		}
	}
}

func packedMatVecParallel(kind int, globalScale float32, raw, scales []byte, cols int, x, out []float32) {
	packedMatTriple(kind, globalScale, raw, scales, cols, x, out, nil, nil, nil, nil)
}

type matBatchJob struct {
	m        *Matrix
	raw      []byte
	scales   []byte
	rawBuf   *SharedBuf
	scaleBuf *SharedBuf
	x        []float32
	out      []float32
}

func runPinnedBatch(jobs []matBatchJob) {
	for _, jb := range jobs {
		raw, sc := jb.raw, jb.scales
		if raw == nil && jb.rawBuf != nil {
			raw, sc = jb.rawBuf.Bytes(), jb.scaleBuf.Bytes()
		}
		if raw != nil {
			jb.m.MatVecData(raw, sc, jb.x, jb.out)
		} else {
			jb.m.MatVecRows(0, jb.m.rows, jb.x, jb.out)
		}
	}
}

func bf16AttnStep(q, r, sinks, relProj []float32, dRel int, kCache, vCache []uint16, out []float32,
	heads, kvHeads, headDim int, isSWA bool, window, pos, startPos int, invSqrtD float32) {
	nCtx := pos - startPos + 1
	kvGroup := heads / kvHeads
	kvDim := kvHeads * headDim
	relLimit := len(relProj) / dRel
	scores := make([]float32, nCtx)
	for h := 0; h < heads; h++ {
		kvh := h / kvGroup
		qh := q[h*headDim : (h+1)*headDim]
		rh := r[h*dRel : (h+1)*dRel]
		sink := sinks[h]
		mx := float32(0)
		for idx := 0; idx < nCtx; idx++ {
			kpPos := startPos + idx
			slot := kpPos
			if isSWA {
				slot = kpPos % window
			}
			kk := kCache[slot*kvDim+kvh*headDim : slot*kvDim+(kvh+1)*headDim]
			var dot float32
			for d := 0; d < headDim; d++ {
				dot += qh[d] * math.Float32frombits(uint32(kk[d])<<16)
			}
			dist := pos - kpPos
			var relBias float32
			if dist < relLimit {
				rp := relProj[dist*dRel : (dist+1)*dRel]
				for d := 0; d < dRel; d++ {
					relBias += rh[d] * rp[d]
				}
			}
			sc := dot*invSqrtD + relBias - sink
			scores[idx] = sc
			if sc > mx {
				mx = sc
			}
		}
		den := float32(math.Exp(float64(0.0 - mx)))
		outH := out[h*headDim : (h+1)*headDim]
		for d := range outH {
			outH[d] = 0
		}
		for idx := 0; idx < nCtx; idx++ {
			p := float32(math.Exp(float64(scores[idx] - mx)))
			den += p
			kpPos := startPos + idx
			slot := kpPos
			if isSWA {
				slot = kpPos % window
			}
			vv := vCache[slot*kvDim+kvh*headDim : slot*kvDim+(kvh+1)*headDim]
			for d := 0; d < headDim; d++ {
				outH[d] += p * math.Float32frombits(uint32(vv[d])<<16)
			}
		}
		invDen := 1.0 / den
		for d := 0; d < headDim; d++ {
			outH[d] *= invDen
		}
	}
}

func q4EncodeF32(src []float32, dst []byte) {
	nb := len(src) / 32
	for b := 0; b < nb; b++ {
		x := src[b*32 : (b+1)*32]
		var amax float32
		for _, v := range x {
			if v < 0 {
				v = -v
			}
			if v > amax {
				amax = v
			}
		}
		d := amax / 7.0
		var id float32
		if d > 0 {
			id = 1.0 / d
		}
		h := float32ToF16(d)
		dst[b*18] = byte(h)
		dst[b*18+1] = byte(h >> 8)
		qs := dst[b*18+2 : b*18+18]
		for j := 0; j < 16; j++ {
			v0 := int(math.Round(float64(x[j]*id))) + 8
			v1 := int(math.Round(float64(x[j+16]*id))) + 8
			if v0 < 0 {
				v0 = 0
			} else if v0 > 15 {
				v0 = 15
			}
			if v1 < 0 {
				v1 = 0
			} else if v1 > 15 {
				v1 = 15
			}
			qs[j] = byte(v0 | (v1 << 4))
		}
	}
}

func float32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int((b>>23)&0xff) - 127 + 15
	man := uint16((b >> 13) & 0x3ff)
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | man
}

func f16ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1f)
	man := uint32(h & 0x3ff)
	if exp == 0 {
		if man == 0 {
			return math.Float32frombits(sign)
		}
		return float32(math.Ldexp(float64(man), -24))
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7f800000 | (man << 13))
	}
	return math.Float32frombits(sign | ((exp + 112) << 23) | (man << 13))
}

func q4AttnStep(q, r, sinks, relProj []float32, dRel int, kCache, vCache []byte, out []float32,
	heads, kvHeads, headDim, pos, startPos int, invSqrtD float32) {
	nCtx := pos - startPos + 1
	kvGroup := heads / kvHeads
	nb := headDim / 32
	headBytes := nb * 18
	kvStride := kvHeads * headBytes
	relLimit := len(relProj) / dRel
	scores := make([]float32, nCtx)
	for h := 0; h < heads; h++ {
		kvh := h / kvGroup
		qh := q[h*headDim : (h+1)*headDim]
		rh := r[h*dRel : (h+1)*dRel]
		sink := sinks[h]
		mx := float32(0)
		for idx := 0; idx < nCtx; idx++ {
			kpPos := startPos + idx
			kk := kCache[kpPos*kvStride+kvh*headBytes:]
			var dot float32
			for b := 0; b < nb; b++ {
				sc := f16ToFloat32(uint16(kk[b*18]) | uint16(kk[b*18+1])<<8)
				qs := kk[b*18+2 : b*18+18]
				var bd float32
				for j := 0; j < 16; j++ {
					bd += float32(int(qs[j]&15)-8) * qh[b*32+j]
					bd += float32(int(qs[j]>>4)-8) * qh[b*32+16+j]
				}
				dot += bd * sc
			}
			dist := pos - kpPos
			var relBias float32
			if dist < relLimit {
				rp := relProj[dist*dRel : (dist+1)*dRel]
				for d := 0; d < dRel; d++ {
					relBias += rh[d] * rp[d]
				}
			}
			sc := dot*invSqrtD + relBias - sink
			scores[idx] = sc
			if sc > mx {
				mx = sc
			}
		}
		den := float32(math.Exp(float64(0.0 - mx)))
		outH := out[h*headDim : (h+1)*headDim]
		for d := range outH {
			outH[d] = 0
		}
		for idx := 0; idx < nCtx; idx++ {
			p := float32(math.Exp(float64(scores[idx] - mx)))
			den += p
			kpPos := startPos + idx
			vv := vCache[kpPos*kvStride+kvh*headBytes:]
			for b := 0; b < nb; b++ {
				ps := p * f16ToFloat32(uint16(vv[b*18])|uint16(vv[b*18+1])<<8)
				qs := vv[b*18+2 : b*18+18]
				for j := 0; j < 16; j++ {
					outH[b*32+j] += ps * float32(int(qs[j]&15)-8)
					outH[b*32+16+j] += ps * float32(int(qs[j]>>4)-8)
				}
			}
		}
		invDen := 1.0 / den
		for d := 0; d < headDim; d++ {
			outH[d] *= invDen
		}
	}
}

func fastRMSNorm(dst, x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+eps))
	if w != nil {
		for i, v := range x {
			dst[i] = v * inv * w[i]
		}
	} else {
		for i, v := range x {
			dst[i] = v * inv
		}
	}
}

func fastLoopCtrlCombine(cur, msg, gain, forget, out []float32) {
	for i := range cur {
		g := float32(math.Tanh(float64(gain[i])))
		f := float32(math.Tanh(float64(forget[i])))
		out[i] = (1.0-f)*cur[i] + g*msg[i]
	}
}

func fastLoopCtrlApply(c *LoopController, cur, msg, out []float32, eps float64) bool {
	return false
}

func fastAttnResMix(blocks [][]float32, cur []float32, queries [][]float32, eps float64) ([][]float32, bool) {
	return nil, false
}

func bf16ToQ8_0(src, dst, scales []byte, rows, cols int) {
	nb := cols / 32
	for r := 0; r < rows; r++ {
		for b := 0; b < nb; b++ {
			var buf [32]float32
			var amax float32
			for k := 0; k < 32; k++ {
				off := (r*cols + b*32 + k) * 2
				u := uint32(src[off]) | uint32(src[off+1])<<8
				v := math.Float32frombits(u << 16)
				buf[k] = v
				if v < 0 {
					v = -v
				}
				if v > amax {
					amax = v
				}
			}
			d := amax / 127.0
			var inv float32
			if d > 0 {
				inv = 1.0 / d
			}
			h := float32ToF16(d)
			soff := (r*nb + b) * 2
			scales[soff] = byte(h)
			scales[soff+1] = byte(h >> 8)
			for k := 0; k < 32; k++ {
				q := int(math.Round(float64(buf[k] * inv)))
				if q < -127 {
					q = -127
				} else if q > 127 {
					q = 127
				}
				dst[r*cols+b*32+k] = byte(int8(q))
			}
		}
	}
}

func fastSoftcap(logits []float32, capVal float32) {
	for i, v := range logits {
		logits[i] = capVal * float32(math.Tanh(float64(v/capVal)))
	}
}

func fastL2Clip(x, scale []float32, nHeads, headDim int, threshold float32) {
	for h := 0; h < nHeads; h++ {
		base := h * headDim
		var sum float64
		for d := 0; d < headDim; d++ {
			v := x[base+d]
			if scale != nil {
				v *= scale[base+d]
				x[base+d] = v
			}
			sum += float64(v) * float64(v)
		}
		norm := float32(math.Sqrt(sum))
		if norm > threshold {
			s := threshold / norm
			for d := 0; d < headDim; d++ {
				x[base+d] *= s
			}
		}
	}
}

func fastSConvStep(out, cur, staticW []float32, staticTapMajor bool, dynTaps []float32, buf [][]float32, kernelSize, nHeads int, scale float32) bool {
	return false
}
