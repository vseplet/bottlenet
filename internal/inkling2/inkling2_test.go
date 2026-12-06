package inkling2

import (
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/vseplet/bottlenet/internal/safetensors"
)

func TestLoadInkling2MiniConfig(t *testing.T) {
	p := filepath.Join("..", "..", "models", "Inkling-2-Mini", "config.json")
	if _, err := os.Stat(p); err != nil {
		t.Skip("models/Inkling-2-Mini/config.json not present")
	}
	c, err := LoadConfig(p)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	if c.LogicalLayers() != 48 {
		t.Fatalf("expected 48 logical layers, got %d", c.LogicalLayers())
	}
	if c.IsLocalLayer(5) || !c.IsLocalLayer(6) {
		t.Fatalf("unexpected local/global layer classification")
	}
}

func TestNVFP4MatVec(t *testing.T) {
	cols := 32
	rows := 2
	// E2M1 codes: 2 (+1.0), 4 (+2.0), 10 (-1.0)
	// Row 0: all 0x22 (+1.0), scale byte = 0x38 (1.0 in E4M3FN)
	// Row 1: all 0x44 (+2.0), scale byte = 0x38 (1.0 in E4M3FN)
	if fp8Values[0x38] != 1.0 {
		t.Fatalf("expected fp8Values[0x38] == 1.0, got %v", fp8Values[0x38])
	}
	raw := make([]byte, rows*(cols/2))
	for j := 0; j < cols/2; j++ {
		raw[j] = 0x22
		raw[cols/2+j] = 0x44
	}
	scales := []byte{0x38, 0x38, 0x38, 0x38}
	x := make([]float32, cols)
	for i := range x {
		x[i] = 0.5
	}
	out := make([]float32, rows)
	globalScale := float32(2.0)
	packedMatTriple(int(KindNVFP4), globalScale, raw, scales, cols, x, out, nil, nil, nil, nil)
	// Row 0: 32 * 1.0 * 0.5 * 2.0 = 32.0
	// Row 1: 32 * 2.0 * 0.5 * 2.0 = 64.0
	if math.Abs(float64(out[0]-32.0)) > 1e-5 || math.Abs(float64(out[1]-64.0)) > 1e-5 {
		t.Fatalf("NVFP4 matvec mismatch: got %v, want [32 64]", out)
	}
}

func TestMXFP8MatVec(t *testing.T) {
	cols := 32
	rows := 1
	raw := make([]byte, cols)
	for i := range raw {
		raw[i] = 0x38 // 1.0 in E4M3FN
	}
	scales := []byte{128} // 2^(128-127) = 2.0
	x := make([]float32, cols)
	for i := range x {
		x[i] = 1.5
	}
	out := make([]float32, rows)
	packedMatTriple(int(KindMXFP8), 1.0, raw, scales, cols, x, out, nil, nil, nil, nil)
	// 32 * 1.0 * 2.0 * 1.5 = 96.0
	if math.Abs(float64(out[0]-96.0)) > 1e-5 {
		t.Fatalf("MXFP8 matvec mismatch: got %v, want 96", out[0])
	}
}

func TestSiTU(t *testing.T) {
	gateUp := []float32{1.0, 2.0, -1.0, 3.0} // interleaved [gate_0, up_0, gate_1, up_1]
	dst := make([]float32, 2)
	situ(dst, gateUp, 2, 4.0, 25.0)
	for i := 0; i < 2; i++ {
		g, u := float64(gateUp[2*i]), float64(gateUp[2*i+1])
		want := (4.0 * math.Tanh(g/4.0) * (1.0 / (1.0 + math.Exp(-g)))) * (25.0 * math.Tanh(u/25.0))
		if math.Abs(float64(dst[i])-want) > 1e-5 {
			t.Fatalf("situ[%d] = %v, want %v", i, dst[i], want)
		}
	}
}

func TestTinyOracleToken371(t *testing.T) {
	dir := filepath.Join("..", "..", "models", "tiny-inkling2-loop-trl")
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Skip("tiny-inkling2-loop-trl not present")
	}
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	m, err := OpenModel(st, c)
	if err != nil {
		t.Fatal(err)
	}
	logits, err := m.Step(371)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int, len(logits))
	for i := range ids {
		ids[i] = i
	}
	sort.Slice(ids, func(i, j int) bool { return logits[ids[i]] > logits[ids[j]] })
	t.Logf("Go top5 ids: %v vals: [%.4f %.4f %.4f %.4f %.4f]",
		ids[:5], logits[ids[0]], logits[ids[1]], logits[ids[2]], logits[ids[3]], logits[ids[4]])
	if ids[0] != 58561 {
		t.Fatalf("top1 = %d, want 58561 (PyTorch oracle)", ids[0])
	}
}

func TestTinyOracle5Tokens(t *testing.T) {
	dir := filepath.Join("..", "..", "models", "tiny-inkling2-loop-trl")
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Skip("tiny-inkling2-loop-trl not present")
	}
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	m, err := OpenModel(st, c)
	if err != nil {
		t.Fatal(err)
	}
	var logits []float32
	for _, tok := range []int{371, 151451, 149879, 151194, 149884} {
		logits, err = m.Step(tok)
		if err != nil {
			t.Fatal(err)
		}
	}
	ids := make([]int, len(logits))
	for i := range ids {
		ids[i] = i
	}
	sort.Slice(ids, func(i, j int) bool { return logits[ids[i]] > logits[ids[j]] })
	t.Logf("Go 5tok top5 ids: %v vals: [%.4f %.4f %.4f %.4f %.4f]",
		ids[:5], logits[ids[0]], logits[ids[1]], logits[ids[2]], logits[ids[3]], logits[ids[4]])
	if ids[0] != 128975 {
		t.Fatalf("top1 = %d, want 128975 (PyTorch oracle)", ids[0])
	}
}

func TestMXFP8AllBytes(t *testing.T) {
	cols := 256
	raw := make([]byte, cols)
	for i := range raw {
		b := byte(i)
		if b&0x7f == 0x7f {
			b = 0 // skip E4M3 NaN encodings
		}
		raw[i] = b
	}
	scales := make([]byte, cols/32)
	for i := range scales {
		scales[i] = byte(120 + i)
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(i%7-3) * 0.25
	}
	out := make([]float32, 1)
	packedMatTriple(int(KindMXFP8), 1.0, raw, scales, cols, x, out, nil, nil, nil, nil)
	var want float32
	for j := 0; j < cols; j++ {
		want += fp8Values[raw[j]] * ue8m0Values[scales[j/32]] * x[j]
	}
	if math.Abs(float64(out[0]-want)) > 1e-3 {
		t.Fatalf("MXFP8 all-bytes mismatch: got %v, want %v", out[0], want)
	}
}

func TestNVFP4AllBytes(t *testing.T) {
	cols := 512
	raw := make([]byte, cols/2)
	for i := range raw {
		raw[i] = byte(i)
	}
	scales := make([]byte, cols/16)
	for i := range scales {
		scales[i] = 0x38 // 1.0
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(i%11-5) * 0.1
	}
	out := make([]float32, 1)
	packedMatTriple(int(KindNVFP4), 0.5, raw, scales, cols, x, out, nil, nil, nil, nil)
	var want float32
	for j := 0; j < cols; j++ {
		want += e2m1[(raw[j/2]>>uint((j&1)*4))&15] * fp8Values[scales[j/16]] * x[j]
	}
	want *= 0.5
	if math.Abs(float64(out[0]-want)) > 1e-2 {
		t.Fatalf("NVFP4 all-bytes mismatch: got %v, want %v", out[0], want)
	}
}

func TestQ4KVAccuracy(t *testing.T) {
	const heads, kvHeads, headDim, dRel, nCtx = 24, 8, 128, 16, 16
	kvDim := kvHeads * headDim
	q4Bytes := (kvDim / 32) * 18
	q := make([]float32, heads*headDim)
	r := make([]float32, heads*dRel)
	sinks := make([]float32, heads)
	relProj := make([]float32, 32*dRel)
	for i := range q {
		q[i] = float32((i%13)-6) * 0.1
	}
	for i := range r {
		r[i] = float32((i%7)-3) * 0.05
	}
	for i := range relProj {
		relProj[i] = float32((i%5)-2) * 0.02
	}
	kBF16 := make([]uint16, nCtx*kvDim)
	vBF16 := make([]uint16, nCtx*kvDim)
	kQ4 := make([]byte, nCtx*q4Bytes)
	vQ4 := make([]byte, nCtx*q4Bytes)
	kf := make([]float32, kvDim)
	vf := make([]float32, kvDim)
	for pos := 0; pos < nCtx; pos++ {
		for d := 0; d < kvDim; d++ {
			kf[d] = float32(((pos*7+d)%19)-9) * 0.12
			vf[d] = float32(((pos*11+d)%17)-8) * 0.12
			bk := math.Float32bits(kf[d])
			bv := math.Float32bits(vf[d])
			kBF16[pos*kvDim+d] = uint16((bk + 0x7fff + ((bk >> 16) & 1)) >> 16)
			vBF16[pos*kvDim+d] = uint16((bv + 0x7fff + ((bv >> 16) & 1)) >> 16)
		}
		q4EncodeF32(kf, kQ4[pos*q4Bytes:(pos+1)*q4Bytes])
		q4EncodeF32(vf, vQ4[pos*q4Bytes:(pos+1)*q4Bytes])
	}
	outBF16 := make([]float32, heads*headDim)
	outQ4 := make([]float32, heads*headDim)
	invSqrtD := float32(1.0 / math.Sqrt(float64(headDim)))
	bf16AttnStep(q, r, sinks, relProj, dRel, kBF16, vBF16, outBF16, heads, kvHeads, headDim, false, 1024, nCtx-1, 0, invSqrtD)
	q4AttnStep(q, r, sinks, relProj, dRel, kQ4, vQ4, outQ4, heads, kvHeads, headDim, nCtx-1, 0, invSqrtD)
	var maxDiff float64
	for i := range outBF16 {
		if d := math.Abs(float64(outBF16[i] - outQ4[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 0.08 {
		t.Fatalf("Q4 KV attention maxDiff=%v > 0.08", maxDiff)
	}
}

func TestPrefillMatchesStep(t *testing.T) {
	dir := filepath.Join("..", "..", "models", "tiny-inkling2-loop-trl")
	if _, err := os.Stat(dir); err != nil {
		t.Skip("tiny-inkling2-loop-trl not present")
	}
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	toks := []int{371, 412, 515, 620, 710}
	m1, err := OpenModel(store, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := m1.ConfigureMemory(1 << 30); err != nil {
		t.Fatal(err)
	}
	var want []float32
	for _, id := range toks {
		if want, err = m1.Step(id); err != nil {
			t.Fatal(err)
		}
	}

	m2, err := OpenModel(store, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := m2.ConfigureMemory(1 << 30); err != nil {
		t.Fatal(err)
	}
	got, err := m2.Prefill(toks)
	if err != nil {
		t.Fatal(err)
	}
	var maxDiff float64
	for i := range want {
		if d := math.Abs(float64(want[i] - got[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-3 {
		t.Fatalf("Prefill vs Step maxDiff=%v > 1e-3", maxDiff)
	}
}

func TestGPUCoreMatchesCPU(t *testing.T) {
	dir := filepath.Join("..", "..", "models", "tiny-inkling2-loop-trl")
	if _, err := os.Stat(dir); err != nil {
		t.Skip("tiny-inkling2-loop-trl not present")
	}
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	mGPU, err := OpenModel(store, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := mGPU.ConfigureMemory(1 << 30); err != nil {
		t.Fatal(err)
	}
	mCPU, err := OpenModel(store, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := mCPU.ConfigureMemory(1 << 30); err != nil {
		t.Fatal(err)
	}
	mCPU.gpuCore = nil

	for step, tok := range []int{371, 412, 515} {
		g, err := mGPU.Step(tok)
		if err != nil {
			t.Fatal(err)
		}
		w, err := mCPU.Step(tok)
		if err != nil {
			t.Fatal(err)
		}
		var maxDiff float64
		for i := range w {
			if d := math.Abs(float64(w[i] - g[i])); d > maxDiff {
				maxDiff = d
			}
		}
		t.Logf("step %d tok %d maxDiff=%v", step, tok, maxDiff)
		if maxDiff > 1e-3 {
			t.Fatalf("step %d maxDiff=%v > 1e-3", step, maxDiff)
		}
	}
}

func BenchmarkMetalMoE(b *testing.B) {
	if !initMetal() {
		b.Skip("metal unavailable")
	}
	const hidden, inter, k = 2304, 1152, 8
	experts := make([]*ExpertPair, k)
	idxs := make([]int, k)
	ids := make([]int, k)
	wts := make([]float32, k)
	for i := 0; i < k; i++ {
		idxs[i], ids[i], wts[i] = i, i, 0.125
		w13 := &Matrix{kind: KindNVFP4, rows: 2 * inter, cols: hidden, rowBytes: hidden / 2, scaleBytes: hidden / 16, globalScale: 1.0}
		w13.rawBuf = allocSharedBuf(w13.rows * w13.rowBytes)
		w13.scaleBuf = allocSharedBuf(w13.rows * w13.scaleBytes)
		w13.pinned, w13.pinScale = w13.rawBuf.Bytes(), w13.scaleBuf.Bytes()
		w2 := &Matrix{kind: KindNVFP4, rows: hidden, cols: inter, rowBytes: inter / 2, scaleBytes: inter / 16, globalScale: 1.0}
		w2.rawBuf = allocSharedBuf(w2.rows * w2.rowBytes)
		w2.scaleBuf = allocSharedBuf(w2.rows * w2.scaleBytes)
		w2.pinned, w2.pinScale = w2.rawBuf.Bytes(), w2.scaleBuf.Bytes()
		experts[i] = &ExpertPair{W13: w13, W2: w2}
	}
	x := make([]float32, hidden)
	out := make([]float32, hidden)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		metalRunMoEBatch(experts, nil, idxs, ids, x, wts, out, hidden, inter, 7.0, 7.0)
	}
	b.StopTimer()
	bytesPerCall := float64(k) * float64(2*inter*(hidden/2+hidden/16)+hidden*(inter/2+inter/16))
	b.ReportMetric(bytesPerCall*float64(b.N)/b.Elapsed().Seconds()/1e9, "GB/s")
}

func BenchmarkMetalQKV(b *testing.B) {
	if !initMetal() {
		b.Skip("metal unavailable")
	}
	const rows, cols = 7064, 2304
	m := &Matrix{kind: KindBF16, rows: rows, cols: cols, rowBytes: cols * 2, globalScale: 1.0}
	m.rawBuf = allocSharedBuf(rows * cols * 2)
	m.pinned = m.rawBuf.Bytes()
	x := make([]float32, cols)
	out := make([]float32, rows)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		metalRunMatrix(m, x, out)
	}
	b.StopTimer()
	b.ReportMetric(float64(rows*cols*2)*float64(b.N)/b.Elapsed().Seconds()/1e9, "GB/s")
}

func TestMTPAcceptanceSmoke(t *testing.T) {
	if os.Getenv("INKLING_TEST_MTP") != "1" {
		t.Skip("set INKLING_TEST_MTP=1 to run full Inkling-2-Mini MTP acceptance smoke test")
	}
	dir := filepath.Join("..", "..", "models", "Inkling-2-Mini")
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenIndex(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	m, err := OpenModel(st, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.ConfigureMemory(12 << 30); err != nil {
		t.Fatal(err)
	}
	m.CaptureTargets = true
	mtp, err := OpenMTP(filepath.Join(dir, "mtp.safetensors"), m)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{371, 412, 515, 620, 710, 820, 930, 1024}
	// Use a real English prompt via BPE token IDs (or check acceptance on coherent text).
	// Token IDs for "Explain in deep technical detail how Apple Silicon unified memory works:"
	prompt = []int{371, 151451, 149879, 151194, 149884, 128975, 220, 371}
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
	argmax := func(v []float32) int {
		best, bv := 0, v[0]
		for i, x := range v {
			if x > bv {
				bv = x
				best = i
			}
		}
		return best
	}
	anchor := argmax(logits)
	anchorPos := len(prompt)
	totalMatch := 0
	for round := 0; round < 8; round++ {
		logits, err = m.Step(anchor)
		if err != nil {
			t.Fatal(err)
		}
		if err := mtp.WriteContextKV(m.LastTargets, anchorPos); err != nil {
			t.Fatal(err)
		}
		draft, err := mtp.DraftBlock(anchor, anchorPos, m.LastTargets)
		if err != nil {
			t.Fatal(err)
		}
		nextTrue := argmax(logits)
		matches := 0
		if draft[0] == nextTrue {
			matches = 1
		}
		t.Logf("round %d anchor=%d draft=%v firstTrue=%d match0=%d", round, anchor, draft, nextTrue, matches)
		totalMatch += matches
		anchor = nextTrue
		anchorPos++
	}
	t.Logf("first-token match: %d/8", totalMatch)
}

func TestVerifyBatchMatchesStep(t *testing.T) {
	dir := filepath.Join("..", "..", "models", "tiny-inkling2-loop-trl")
	if _, err := os.Stat(dir); err != nil {
		t.Skip("tiny-inkling2-loop-trl not present")
	}
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	toks := []int{371, 412, 515, 620, 710}
	m1, err := OpenModel(store, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := m1.ConfigureMemory(1 << 30); err != nil {
		t.Fatal(err)
	}
	m1.CaptureTargets = true
	var want []float32
	for _, id := range toks {
		if want, err = m1.Step(id); err != nil {
			t.Fatal(err)
		}
	}

	m2, err := OpenModel(store, c)
	if err != nil {
		t.Fatal(err)
	}
	if err := m2.ConfigureMemory(1 << 30); err != nil {
		t.Fatal(err)
	}
	gotAll, tAll, err := m2.VerifyBatch(toks)
	if err != nil {
		t.Fatal(err)
	}
	got := gotAll[len(gotAll)-1]
	var maxDiff float64
	for i := range want {
		if d := math.Abs(float64(want[i] - got[i])); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-3 {
		t.Fatalf("VerifyBatch vs Step maxDiff=%v > 1e-3", maxDiff)
	}
	lastT := tAll[len(tAll)-1]
	for ti := 0; ti < 4; ti++ {
		if len(m1.LastTargets[ti]) == 0 || len(lastT[ti]) == 0 {
			continue
		}
		var td float64
		for i := range m1.LastTargets[ti] {
			if d := math.Abs(float64(m1.LastTargets[ti][i] - lastT[ti][i])); d > td {
				td = d
			}
		}
		if td > 5e-3 {
			t.Fatalf("target[%d] maxDiff=%v > 5e-3", ti, td)
		}
	}
}
