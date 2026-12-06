//go:build !(darwin && arm64 && cgo)

package inkling2

import (
	"fmt"
	"os"
)

func setNoCache(f *os.File) {}

func ggmlDequantToF32(typ int, src []byte, dst []float32) error {
	if typ == 0 {
		decodeF32Slice(dst, src[:len(dst)*4])
		return nil
	}
	return fmt.Errorf("ggml dequant type %d requires darwin/arm64 cgo", typ)
}

func ggmlTypeInfo(typ int) (blckSize int64, typeSize int64) {
	return 1, 4
}
