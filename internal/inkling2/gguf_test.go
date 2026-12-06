package inkling2

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
	"time"
)

func TestGGUFOpenAndConfig(t *testing.T) {
	path := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("gguf model not present")
	}
	gs, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()

	c := gs.Config()
	if c.ModelType != "inkling2_loop" || c.Text.Layers != 24 || c.Text.Experts != 128 {
		t.Fatalf("unexpected config: %+v", c)
	}
	if c.Text.MLPGateSoftcap != 4.0 || c.Text.MLPUpSoftcap != 25.0 {
		t.Fatalf("unexpected softcaps: gate=%v up=%v", c.Text.MLPGateSoftcap, c.Text.MLPUpSoftcap)
	}
}

func TestGenerateGGMLGridsHeader(t *testing.T) {
	if os.Getenv("GEN_GRIDS") != "1" {
		t.Skip("set GEN_GRIDS=1 to regenerate ggml_grids_darwin.h")
	}
	var sb strings.Builder
	sb.WriteString("// Auto-generated from libggml-base type traits.\n#pragma once\n\n")

	// 1. ksigns_iq2xs[128] via IQ2_XS (type 17): d=1.0 (0x3c00), scales[0]=0x01 (db=1.0*1.5*0.25=0.375),
	// Wait: use IQ2_XXS (type 16) with grid[0] (all 1s?), let's check grid[0] first!
	// Probe IQ2_XXS grid[0..255]: d=4.0 (0x4400) -> aux32>>28 = 0 -> db = 4.0 * 0.5 * 0.25 = 0.5? No, d=8.0 (0x4800) -> db = 8*0.5*0.25 = 1.0!
	src16 := make([]byte, 66)
	binary.LittleEndian.PutUint16(src16[0:2], 0x4800) // d = 8.0 -> db = 1.0 when aux32>>28 == 0
	dst := make([]float32, 256)
	sb.WriteString("constant uchar kIQ2XXSGrid[256][8] = {\n")
	for g := 0; g < 256; g++ {
		src16[2] = byte(g)
		_ = ggmlDequantToF32(16, src16, dst)
		sb.WriteString("    {")
		for k := 0; k < 8; k++ {
			v := int(math.Round(math.Abs(float64(dst[k]))))
			if k > 0 {
				sb.WriteString(",")
			}
			sb.WriteString(fmt.Sprintf("%d", v))
		}
		sb.WriteString("},\n")
	}
	sb.WriteString("};\n\n")

	// 2. ksigns_iq2xs[128] via IQ2_XS (type 17): d=8.0 (0x4800), scales[0]=0 (db=1.0), qs[0] = (s << 9) | 0
	// Find a grid index in IQ2_XS with all non-zero entries first!
	src17 := make([]byte, 74)
	binary.LittleEndian.PutUint16(src17[0:2], 0x4800) // d = 8.0 -> db = 1.0 when scales[0]&15 == 0
	nzIdx17 := -1
	for g := 0; g < 512; g++ {
		binary.LittleEndian.PutUint16(src17[2:4], uint16(g))
		_ = ggmlDequantToF32(17, src17, dst)
		ok := true
		for k := 0; k < 8; k++ {
			if dst[k] == 0 {
				ok = false
				break
			}
		}
		if ok {
			nzIdx17 = g
			break
		}
	}
	if nzIdx17 < 0 {
		t.Fatal("no all-nonzero grid entry in IQ2_XS")
	}
	sb.WriteString("constant uchar kSignsIQ2XS[128] = {")
	for s := 0; s < 128; s++ {
		binary.LittleEndian.PutUint16(src17[2:4], uint16(nzIdx17|(s<<9)))
		_ = ggmlDequantToF32(17, src17, dst)
		var mask uint8
		for k := 0; k < 8; k++ {
			if dst[k] < 0 {
				mask |= 1 << k
			}
		}
		if s%16 == 0 {
			sb.WriteString("\n    ")
		}
		sb.WriteString(fmt.Sprintf("0x%02x,", mask))
	}
	sb.WriteString("\n};\n\n")

	// 3. kIQ2XSGrid[512][8]
	sb.WriteString("constant uchar kIQ2XSGrid[512][8] = {\n")
	for g := 0; g < 512; g++ {
		binary.LittleEndian.PutUint16(src17[2:4], uint16(g))
		_ = ggmlDequantToF32(17, src17, dst)
		sb.WriteString("    {")
		for k := 0; k < 8; k++ {
			v := int(math.Round(math.Abs(float64(dst[k]))))
			if k > 0 {
				sb.WriteString(",")
			}
			sb.WriteString(fmt.Sprintf("%d", v))
		}
		sb.WriteString("},\n")
	}
	sb.WriteString("};\n\n")

	// 4. kIQ2SGrid[1024][8] via IQ2_S (type 22): d=8.0 (0x4800), scales[0]=0 (db=1.0)
	src22 := make([]byte, 82)
	binary.LittleEndian.PutUint16(src22[0:2], 0x4800)
	sb.WriteString("constant uchar kIQ2SGrid[1024][8] = {\n")
	for g := 0; g < 1024; g++ {
		src22[2] = byte(g & 0xff)
		src22[66] = byte((g >> 8) & 3) // qh[0] bits 0..1
		_ = ggmlDequantToF32(22, src22, dst)
		sb.WriteString("    {")
		for k := 0; k < 8; k++ {
			v := int(math.Round(math.Abs(float64(dst[k]))))
			if k > 0 {
				sb.WriteString(",")
			}
			sb.WriteString(fmt.Sprintf("%d", v))
		}
		sb.WriteString("},\n")
	}
	sb.WriteString("};\n\n")

	// 5. kIQ1SGrid[2048][8] via IQ1_S (type 19): d=1.0 (0x3c00), qh[0] bits 12..14 = 0 -> dl=1.0, bit 15 = 0 -> delta=+0.125
	src19 := make([]byte, 50)
	binary.LittleEndian.PutUint16(src19[0:2], 0x3c00)
	sb.WriteString("constant char kIQ1SGrid[2048][8] = {\n")
	for g := 0; g < 2048; g++ {
		src19[2] = byte(g & 0xff)
		binary.LittleEndian.PutUint16(src19[34:36], uint16((g>>8)&7))
		_ = ggmlDequantToF32(19, src19, dst)
		sb.WriteString("    {")
		for k := 0; k < 8; k++ {
			// dst[k] = dl * (grid_val + 0.125) -> grid_val = round(dst[k] - 0.125)
			v := int(math.Round(float64(dst[k]) - 0.125))
			if k > 0 {
				sb.WriteString(",")
			}
			sb.WriteString(fmt.Sprintf("%d", v))
		}
		sb.WriteString("},\n")
	}
	sb.WriteString("};\n")

	if err := os.WriteFile("ggml_grids_darwin.h", []byte(sb.String()), 0644); err != nil {
		t.Fatal(err)
	}
	fmt.Printf("wrote ggml_grids_darwin.h (%d bytes)\n", sb.Len())
}

func TestGGMLMetalVsCPU(t *testing.T) {
	path := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("gguf model not present")
	}
	gs, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	gs.SetRawExperts(true)
	c := gs.Config()

	// Layers covering all 6 MoE types: 0(IQ1_S/Q2_0), 5(IQ2_XXS/NVFP4), 9(IQ2_XS/Q2_0), 16(IQ2_S/Q2_0)
	x := make([]float32, c.Text.HiddenSize)
	for i := range x {
		x[i] = float32((i%17)-8) * 0.05
	}
	crossQ, _ := LoadVector(gs, "model.llm.middle_cycle_cross_pass_queries")
	crossKV, _ := LoadVector(gs, "model.llm.middle_cycle_cross_pass_kv_queries")
	for _, il := range []int{0, 5, 9, 16} {
		lw, err := openLayerWeights(gs, c, il, crossQ, crossKV)
		if err != nil {
			t.Fatalf("layer %d: %v", il, err)
		}
		ep := lw.Experts[0]
		if err := ep.W13.Pin(); err != nil {
			t.Fatal(err)
		}
		if err := ep.W2.Pin(); err != nil {
			t.Fatal(err)
		}
		// CPU reference
		w13CPU := make([]float32, 2*c.Text.IntermediateSize)
		ep.W13.MatVecData(ep.W13.pinned, nil, x, w13CPU)
		actCPU := make([]float32, c.Text.IntermediateSize)
		for i := 0; i < c.Text.IntermediateSize; i++ {
			g := w13CPU[2*i]
			u := w13CPU[2*i+1]
			sig := 1.0 / (1.0 + float32(math.Exp(float64(-g))))
			gCap := c.Text.MLPGateSoftcap * float32(math.Tanh(float64(g/c.Text.MLPGateSoftcap)))
			uCap := c.Text.MLPUpSoftcap * float32(math.Tanh(float64(u/c.Text.MLPUpSoftcap)))
			actCPU[i] = gCap * sig * uCap
		}
		outCPU := make([]float32, c.Text.HiddenSize)
		ep.W2.MatVecData(ep.W2.pinned, nil, actCPU, outCPU)

		// GPU metalRunMoEBatch
		outGPU := make([]float32, c.Text.HiddenSize)
		ok := metalRunMoEBatch(lw.Experts, nil, []int{0}, []int{0}, x, []float32{1.0}, outGPU,
			c.Text.HiddenSize, c.Text.IntermediateSize, c.Text.MLPGateSoftcap, c.Text.MLPUpSoftcap)
		if !ok {
			t.Fatalf("layer %d metalRunMoEBatch failed", il)
		}
		var maxDiff float64
		for i := range outCPU {
			d := math.Abs(float64(outCPU[i] - outGPU[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		fmt.Printf("layer %2d (W13=%2d W2=%2d): maxDiff=%.6f cpu0=%.5f gpu0=%.5f\n",
			il, ep.W13.GGMLType(), ep.W2.GGMLType(), maxDiff, outCPU[0], outGPU[0])
		if maxDiff > 0.05 {
			t.Fatalf("layer %d mismatch too large: %v", il, maxDiff)
		}
	}
}

func ggmlExpertCPU(ep *ExpertPair, x []float32, inter int, gateB, upB float32) []float32 {
	w13 := make([]float32, 2*inter)
	ep.W13.MatVecData(ep.W13.pinned, nil, x, w13)
	act := make([]float32, inter)
	for i := 0; i < inter; i++ {
		g := w13[2*i]
		u := w13[2*i+1]
		sig := float32(1.0 / (1.0 + math.Exp(float64(-g))))
		gCap := gateB * float32(math.Tanh(float64(g)/float64(gateB)))
		uCap := upB * float32(math.Tanh(float64(u)/float64(upB)))
		act[i] = gCap * sig * uCap
	}
	out := make([]float32, len(x))
	ep.W2.MatVecData(ep.W2.pinned, nil, act, out)
	return out
}

func TestGGMLMultiVsCPU(t *testing.T) {
	path := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("gguf model not present")
	}
	gs, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	gs.SetRawExperts(true)
	c := gs.Config()
	hidden := c.Text.HiddenSize
	inter := c.Text.IntermediateSize
	gateB := c.Text.MLPGateSoftcap
	upB := c.Text.MLPUpSoftcap
	crossQ, err := LoadVector(gs, "model.llm.middle_cycle_cross_pass_queries")
	if err != nil {
		t.Fatal(err)
	}
	crossKV, err := LoadVector(gs, "model.llm.middle_cycle_cross_pass_kv_queries")
	if err != nil {
		t.Fatal(err)
	}

	for _, il := range []int{0, 5, 9, 16} {
		lw, err := openLayerWeights(gs, c, il, crossQ, crossKV)
		if err != nil {
			t.Fatalf("layer %d: %v", il, err)
		}
		for _, ei := range []int{0, 1} {
			ep := lw.Experts[ei]
			if err := ep.W13.Pin(); err != nil {
				t.Fatal(err)
			}
			if err := ep.W2.Pin(); err != nil {
				t.Fatal(err)
			}
		}
		ep := lw.Experts[0]
		for _, nb := range []int{1, 4, 20} {
			xs := make([][]float32, nb)
			outs := make([][]float32, nb)
			toks := make([]int, nb)
			wts := make([]float32, nb)
			for bi := 0; bi < nb; bi++ {
				x := make([]float32, hidden)
				for i := range x {
					x[i] = float32(((i*17+bi*3)%23)-11) * 0.03
				}
				xs[bi] = x
				outs[bi] = make([]float32, hidden)
				toks[bi] = bi
				wts[bi] = 1
			}
			tokPos := make([][]int, nb)
			tokWts := make([][]float32, nb)
			for bi := 0; bi < nb; bi++ {
				tokPos[bi] = []int{0}
				tokWts[bi] = []float32{1}
			}
			ok := metalRunMoEGGUF([]verifyExpInput{{
				ep: ep, tokIdx: toks, wts: wts,
			}}, xs, outs, tokPos, tokWts, hidden, inter, gateB, upB)
			if !ok {
				t.Fatalf("layer %d nb %d metalRunMoEGGUF failed", il, nb)
			}
			var maxDiff float64
			for bi := 0; bi < nb; bi++ {
				cpu := ggmlExpertCPU(ep, xs[bi], inter, gateB, upB)
				for i := range cpu {
					d := math.Abs(float64(cpu[i] - outs[bi][i]))
					if d > maxDiff {
						maxDiff = d
					}
				}
			}
			fmt.Printf("multi layer %2d nb %2d (W13=%2d W2=%2d): maxDiff=%.6f\n",
				il, nb, ep.W13.GGMLType(), ep.W2.GGMLType(), maxDiff)
			if maxDiff > 0.05 {
				t.Fatalf("layer %d nb %d mismatch too large: %v", il, nb, maxDiff)
			}
		}

		x := make([]float32, hidden)
		for i := range x {
			x[i] = float32((i%19)-9) * 0.04
		}
		cpu0 := ggmlExpertCPU(ep, x, inter, gateB, upB)
		cpu1 := ggmlExpertCPU(lw.Experts[1], x, inter, gateB, upB)
		want := make([]float32, hidden)
		for i := range want {
			want[i] = 0.3*cpu0[i] + 0.7*cpu1[i]
		}
		got := make([]float32, hidden)
		ok := metalRunMoEGGUF([]verifyExpInput{
			{ep: ep, tokIdx: []int{0}, wts: []float32{0.3}},
			{ep: lw.Experts[1], tokIdx: []int{0}, wts: []float32{0.7}},
		}, [][]float32{x}, [][]float32{got}, [][]int{{0, 1}}, [][]float32{{0.3, 0.7}}, hidden, inter, gateB, upB)
		if !ok {
			t.Fatalf("layer %d mixed metalRunMoEGGUF failed", il)
		}
		var maxDiff float64
		for i := range want {
			d := math.Abs(float64(want[i] - got[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		fmt.Printf("multi layer %2d mix 0.3/0.7: maxDiff=%.6f\n", il, maxDiff)
		if maxDiff > 0.05 {
			t.Fatalf("layer %d mixed mismatch too large: %v", il, maxDiff)
		}
	}
}

func TestDebugPrefillCosine(t *testing.T) {
	path := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("gguf model not present")
	}
	gs, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	m, err := OpenModel(gs, gs.Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(int64(9.5 * (1 << 30))); err != nil {
		t.Fatal(err)
	}
	if m.gpuCore == nil {
		t.Fatal("gpu core unavailable")
	}
	prompt := make([]int, 16)
	for i := range prompt {
		prompt[i] = 791 + (i % 17)
	}
	oldBatch := ggufPrefillBatch
	defer func() { ggufPrefillBatch = oldBatch }()

	for _, n := range []int{4, 16} {
		m.Reset()
		ggufPrefillBatch = true
		batch, err := m.Prefill(prompt[:n])
		if err != nil {
			t.Fatal(err)
		}
		m.Reset()
		ggufPrefillBatch = false
		gpu, err := m.Prefill(prompt[:n])
		if err != nil {
			t.Fatal(err)
		}
		fmt.Printf("n=%2d batch vs gpu-step cosine=%.6f arg %d/%d\n", n, cosineF32(gpu, batch), argmaxF32(gpu), argmaxF32(batch))
	}
}

func stageOuter(t *testing.T, m *Model, tokens []int, batch bool) []float32 {
	t.Helper()
	tc := m.c.Text
	B := len(tokens)
	curs := make([][]float32, B)
	taus := make([]float32, B)
	blockss := make([][][]float32, B)
	for b := 0; b < B; b++ {
		cur := make([]float32, tc.HiddenSize)
		if err := m.embed.ReadRow(tokens[b], cur); err != nil {
			t.Fatal(err)
		}
		rmsNorm(cur, cur, m.embedNorm, tc.NormEps)
		curs[b] = cur
		ratio := float64(b+1) / float64(tc.LogScalingNFloor)
		if ratio < 1 {
			ratio = 1
		}
		taus[b] = float32(1.0) + tc.LogScalingAlpha*float32(math.Log(ratio))
	}
	core := tc.Loop.CoreStart
	if batch {
		var err error
		for il := 0; il < core; il++ {
			if curs, err = m.runLayerBatch(il, il, curs, blockss, nil, 0, taus); err != nil {
				t.Fatal(err)
			}
		}
		return curs[B-1]
	}
	for b := 0; b < B; b++ {
		var blocks [][]float32
		cur := curs[b]
		var err error
		for il := 0; il < core; il++ {
			if cur, err = m.runLayer(il, il, cur, &blocks, nil, b, taus[b]); err != nil {
				t.Fatal(err)
			}
		}
		curs[b] = cur
	}
	return curs[B-1]
}

func TestDebugLengthSweep(t *testing.T) {
	path := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("gguf model not present")
	}
	gs, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	m, err := OpenModel(gs, gs.Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(int64(9.5 * (1 << 30))); err != nil {
		t.Fatal(err)
	}
	oldB, oldM, oldC := ggufPrefillBatch, ggufBatchIndirectMoE, ggufPrefillChunk
	defer func() {
		ggufPrefillBatch, ggufBatchIndirectMoE, ggufPrefillChunk = oldB, oldM, oldC
	}()
	ggufPrefillBatch = true
	ggufBatchIndirectMoE = true
	for _, n := range []int{32, 64, 128} {
		ggufPrefillChunk = n
		prompt := make([]int, n)
		for i := range prompt {
			prompt[i] = 791 + (i % 17)
		}
		ggufPrefillBatch = false
		m.Reset()
		stepLogits, err := m.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		m.Reset()
		ggufPrefillBatch = true
		batchLogits, err := m.Prefill(prompt)
		if err != nil {
			t.Fatal(err)
		}
		fmt.Printf("n=%d chunk=%d cosine=%.6f arg %d/%d\n", n, ggufPrefillChunk, cosineF32(stepLogits, batchLogits), argmaxF32(stepLogits), argmaxF32(batchLogits))
	}
}

func TestGGUFPrefillBatchMatchesStep(t *testing.T) {
	path := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	if _, err := os.Stat(path); err != nil {
		t.Skip("gguf model not present")
	}
	gs, err := OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	m, err := OpenModel(gs, gs.Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(int64(9.5 * (1 << 30))); err != nil {
		t.Fatal(err)
	}
	if m.gpuCore == nil {
		t.Fatal("gpu core unavailable")
	}

	const nPrompt = 200
	const nDecode = 32
	prompt := make([]int, nPrompt)
	for i := range prompt {
		prompt[i] = 791 + (i % 17)
	}
	cont := make([]int, nDecode)
	for i := range cont {
		cont[i] = 1000 + i
	}
	old := ggufPrefillBatch
	oldMoE := ggufBatchIndirectMoE
	defer func() {
		ggufPrefillBatch = old
		ggufBatchIndirectMoE = oldMoE
	}()
	ggufBatchIndirectMoE = true

	// Warm the outer expert cache. A cold step and a warm batch take different
	// load paths and the logits drift even when the math is the same.
	ggufPrefillBatch = false
	if _, err := m.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	m.Reset()

	ggufPrefillBatch = false
	stepLogits, err := m.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	stepArg := make([]int, nDecode)
	for i, tok := range cont {
		logits, err := m.Step(tok)
		if err != nil {
			t.Fatal(err)
		}
		stepArg[i] = argmaxF32(logits)
	}

	m.Reset()
	ggufPrefillBatch = true
	batchLogits, err := m.Prefill(prompt)
	if err != nil {
		t.Fatal(err)
	}
	cos := cosineF32(stepLogits, batchLogits)
	fmt.Printf("prefill cosine=%.6f stepArg=%d batchArg=%d\n", cos, argmaxF32(stepLogits), argmaxF32(batchLogits))
	if argmaxF32(stepLogits) != argmaxF32(batchLogits) {
		t.Fatalf("prefill argmax step %d batch %d", argmaxF32(stepLogits), argmaxF32(batchLogits))
	}
	if cos < 0.999 {
		t.Fatalf("prefill cosine %v < 0.999", cos)
	}
	for i, tok := range cont {
		logits, err := m.Step(tok)
		if err != nil {
			t.Fatal(err)
		}
		got := argmaxF32(logits)
		if got != stepArg[i] {
			t.Fatalf("decode %d argmax batch %d step %d", i, got, stepArg[i])
		}
	}
}

func argmaxF32(v []float32) int {
	best, idx := float32(-1e30), 0
	for i, x := range v {
		if x > best {
			best, idx = x, i
		}
	}
	return idx
}

func cosineF32(a, b []float32) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var dot, na, nb float64
	for i := 0; i < n; i++ {
		af, bf := float64(a[i]), float64(b[i])
		dot += af * bf
		na += af * af
		nb += bf * bf
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestGGUFMTPAcceptance(t *testing.T) {
	if os.Getenv("INKLING_TEST_MTP") != "1" {
		t.Skip("set INKLING_TEST_MTP=1")
	}
	ggufPath := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	cfgPath := "../../models/Inkling-2-Mini/config.json"
	mtpPath := "../../models/Inkling-2-Mini/mtp.safetensors"
	gs, err := OpenGGUF(ggufPath)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	c, err := LoadConfig(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	m, err := OpenModel(gs, gs.Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(12 << 30); err != nil {
		t.Fatal(err)
	}
	m.CaptureTargets = true
	mtp, err := OpenMTPWithConfig(mtpPath, c.MTP, m)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{371, 151451, 149879, 151194, 149884, 128975, 220, 371}
	var logits []float32
	for pos, id := range prompt {
		logits, err = m.Step(id)
		if err != nil {
			t.Fatal(err)
		}
		if err := mtp.WriteContextKV(m.LastTargets, pos); err != nil {
			t.Fatal(err)
		}
	}
	anchor := argmaxF32(logits)
	anchorPos := len(prompt)
	var draftDur time.Duration
	var stepDur time.Duration
	match0 := 0
	rounds := 24
	var prevDraft []int
	for r := 0; r < rounds; r++ {
		t0 := time.Now()
		logits, err = m.Step(anchor)
		if err != nil {
			t.Fatal(err)
		}
		stepDur += time.Since(t0)
		if r > 0 && len(prevDraft) > 0 && prevDraft[0] == anchor {
			match0++
		}
		if err := mtp.WriteContextKV(m.LastTargets, anchorPos); err != nil {
			t.Fatal(err)
		}
		t1 := time.Now()
		draft, err := mtp.DraftBlock(anchor, anchorPos, m.LastTargets)
		if err != nil {
			t.Fatal(err)
		}
		draftDur += time.Since(t1)
		prevDraft = draft
		anchor = argmaxF32(logits)
		anchorPos++
	}
	t.Logf("GGUF MTP (real text): match0=%d/%d avg_step=%.1fms avg_draft=%.1fms",
		match0, rounds-1, float64(stepDur.Milliseconds())/float64(rounds), float64(draftDur.Milliseconds())/float64(rounds))
}

func TestVerifyBatchGPUSpeed(t *testing.T) {
	if os.Getenv("INKLING_TEST_MTP") != "1" {
		t.Skip("set INKLING_TEST_MTP=1")
	}
	ggufPath := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	gs, err := OpenGGUF(ggufPath)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	m, err := OpenModel(gs, gs.Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(12 << 30); err != nil {
		t.Fatal(err)
	}
	prompt := []int{371, 151451, 149879, 151194, 149884, 128975, 220, 371}
	if _, err := m.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	// Warm Step
	l0, err := m.Step(371)
	if err != nil {
		t.Fatal(err)
	}
	m.Prof = Profile{}
	tStep := time.Now()
	l1, err := m.Step(argmaxF32(l0))
	if err != nil {
		t.Fatal(err)
	}
	stepMs := time.Since(tStep).Seconds() * 1000.0
	t.Logf("Step(1) Prof=%+v", m.Prof)

	// Compare VerifyBatchGPU on 5 tokens from snapshot
	toks := []int{argmaxF32(l1), 371, 151451, 149879, 151194}
	snap := m.Snapshot(len(toks))
	tBatch := time.Now()
	logitsAll, err := m.VerifyBatchGPU(toks)
	if err != nil {
		t.Fatal(err)
	}
	batchMs := time.Since(tBatch).Seconds() * 1000.0
	m.Rollback(snap, 1)
	lCheck, err := m.Step(toks[1])
	if err != nil {
		t.Fatal(err)
	}
	if argmaxF32(logitsAll[1]) != argmaxF32(lCheck) {
		t.Fatalf("VerifyBatchGPU[1] argmax %d != Step %d", argmaxF32(logitsAll[1]), argmaxF32(lCheck))
	}
	t.Logf("Step(1)=%.1fms  VerifyBatchGPU(5)=%.1fms  (break-even=%.2f tok)",
		stepMs, batchMs, batchMs/stepMs)
}

func TestPrefillProfile(t *testing.T) {
	if os.Getenv("INKLING_TEST_MTP") == "" {
		t.Skip("set INKLING_TEST_MTP=1 to run")
	}
	ggufPath := "../../models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf"
	gs, err := OpenGGUF(ggufPath)
	if err != nil {
		t.Fatal(err)
	}
	defer gs.Close()
	m, err := OpenModel(gs, gs.Config())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(12 << 30); err != nil {
		t.Fatal(err)
	}
	prompt := make([]int, 1024)
	for i := range prompt {
		prompt[i] = 100 + (i * 137 % 50000)
	}
	t0 := time.Now()
	if _, err := m.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	dt := time.Since(t0).Seconds()
	t.Logf("Prefill(1024 diverse): %.2fs (%.1f tok/s) Prof=%+v", dt, 1024.0/dt, m.Prof)
}
