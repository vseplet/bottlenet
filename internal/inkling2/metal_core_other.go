//go:build !darwin || !arm64 || !cgo

package inkling2

import "fmt"

type gpuCoreState struct{}

func (m *Model) initGPUCore() {}

func (m *Model) runGPUCorePasses(cur []float32, blocks [][]float32, pos int, tau float32, cap23, cap41 []float32) ([]float32, [][]float32, bool) {
	return nil, nil, false
}

func (m *Model) runGPUOuterPass(startLayer, endLayer int, cur []float32, blocks [][]float32, pos int, tau float32) ([]float32, [][]float32, bool) {
	return nil, nil, false
}

func (m *Model) runGPUPipeOuterPass(startLayer, endLayer, B, startPos int, taus []float32) bool {
	return false
}

func (m *Model) runGPUOuterAttnRouter(slot, phys int, cur []float32, blocks *[][]float32, pos int, tau float32,
	ffnInpOut, normedOut []float32) ([]int, []float32, bool) {
	return nil, nil, false
}

func (m *Model) runGPUCoreBatchLayer(pass, li, slot int, curs [][]float32, blockss [][][]float32, banks [][][]float32, bankOuts [][]float32, startPos int, taus []float32) ([][]float32, error) {
	return nil, fmt.Errorf("gpu core batch unavailable")
}

func (m *Model) runGPUBatchLayer(isOuter bool, pass, phys, slot int, curs [][]float32, blockss [][][]float32, banks [][][]float32, bankOuts [][]float32, startPos int, taus []float32) ([][]float32, error) {
	return nil, fmt.Errorf("gpu core batch unavailable")
}

func (m *Model) gpuPipeBegin(curs [][]float32, blockss [][][]float32) error {
	return fmt.Errorf("gpu pipe unavailable")
}

func (m *Model) gpuPipeSavePrelude() {}

func (m *Model) gpuPipeNextPass(pushBank bool) {}

func (m *Model) gpuPipeEnd(B int) ([][]float32, [][]float32, error) {
	return nil, nil, fmt.Errorf("gpu pipe unavailable")
}

func (m *Model) gpuPipeEndAll(B int) ([][]float32, [][][]float32, error) {
	return nil, nil, fmt.Errorf("gpu pipe unavailable")
}

func (m *Model) runGPUPipeLayer(isOuter bool, pass, phys, slot int, B int, startPos int, taus []float32) error {
	return fmt.Errorf("gpu pipe unavailable")
}

func (m *Model) runGPUPipeCorePass(pass, B, startPos int, taus []float32) bool {
	return false
}
