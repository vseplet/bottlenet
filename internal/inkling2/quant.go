package inkling2

import (
	"encoding/binary"
	"math"
)

// E2M1 FP4 values (sign bit 3, 2-bit exponent, 1-bit mantissa).
var e2m1 = [16]float32{
	0, 0.5, 1, 1.5, 2, 3, 4, 6,
	-0, -0.5, -1, -1.5, -2, -3, -4, -6,
}

// E4M3FN lookup table (0..255). NaN encodings (127, 255) map to 0; validated elsewhere if needed.
var fp8Values = func() [256]float32 {
	var t [256]float32
	for i := range t {
		b := byte(i)
		if b&0x7f == 0x7f {
			continue
		}
		sign := float32(1)
		if b&0x80 != 0 {
			sign = -1
		}
		exp := int((b >> 3) & 0x0f)
		man := int(b & 0x07)
		if exp == 0 {
			t[i] = sign * float32(man) * (1.0 / 512.0)
		} else {
			t[i] = sign * float32(1.0+float64(man)/8.0) * float32(math.Ldexp(1, exp-7))
		}
	}
	return t
}()

// UE8M0 scale lookup table (2^(byte - 127)).
var ue8m0Values = func() [256]float32 {
	var t [256]float32
	for i := range t {
		if i == 255 {
			continue
		}
		t[i] = float32(math.Ldexp(1, i-127))
	}
	return t
}()

func decodeBF16Slice(dst []float32, src []byte) {
	for i := range dst {
		dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(src[i*2:])) << 16)
	}
}

func decodeF32Slice(dst []float32, src []byte) {
	for i := range dst {
		dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(src[i*4:]))
	}
}
