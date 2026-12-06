//go:build darwin && arm64 && cgo

package inkling2

/*
#include "metal_darwin.h"
#include "metal_core_darwin.h"
#include <stdlib.h>
*/
import "C"
import (
	_ "embed"
	"unsafe"
)

//go:embed ggml_grids_darwin.h
var ggmlGridsHeader string

//go:embed ggml_metal_kernels.metal
var ggmlMetalKernels string

func init() {
	src := ggmlGridsHeader + "\n" + ggmlMetalKernels
	cs := C.CString(src)
	C.metal_set_ggml_source(cs)
	C.metal_core_set_ggml_source(cs)
	C.free(unsafe.Pointer(cs))
}
