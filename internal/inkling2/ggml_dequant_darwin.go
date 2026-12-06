//go:build darwin && arm64 && cgo

package inkling2

/*
#cgo CFLAGS: -O3 -I/opt/homebrew/opt/ggml/include
#cgo LDFLAGS: -L/opt/homebrew/opt/ggml/lib -lggml-base -Wl,-rpath,/opt/homebrew/opt/ggml/lib
#include <ggml.h>

static inline void ggml_dequant_to_f32(int typ, const void *src, float *dst, int64_t n) {
	const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type)typ);
	if (tr && tr->to_float) {
		tr->to_float(src, dst, n);
	}
}

static inline int64_t ggml_type_blck_size(int typ) {
	const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type)typ);
	return tr ? tr->blck_size : 1;
}

static inline size_t ggml_type_byte_size(int typ) {
	const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type)typ);
	return tr ? tr->type_size : 0;
}
*/
import "C"
import (
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

func init() {
	var params C.struct_ggml_init_params
	params.mem_size = 1024 * 1024
	params.no_alloc = true
	ctx := C.ggml_init(params)
	if ctx != nil {
		C.ggml_free(ctx)
	}
}

func setNoCache(f *os.File) {
	if f != nil {
		syscall.Syscall(syscall.SYS_FCNTL, f.Fd(), syscall.F_NOCACHE, 1)
	}
}

func ggmlDequantToF32(typ int, src []byte, dst []float32) error {
	if len(dst) == 0 {
		return nil
	}
	if typ == 0 { // GGML_TYPE_F32
		decodeF32Slice(dst, src[:len(dst)*4])
		return nil
	}
	if len(src) == 0 {
		return fmt.Errorf("ggml dequant type %d: empty src", typ)
	}
	C.ggml_dequant_to_f32(C.int(typ), unsafe.Pointer(&src[0]), (*C.float)(unsafe.Pointer(&dst[0])), C.int64_t(len(dst)))
	return nil
}

func ggmlTypeInfo(typ int) (blckSize int64, typeSize int64) {
	return int64(C.ggml_type_blck_size(C.int(typ))), int64(C.ggml_type_byte_size(C.int(typ)))
}
