package inkling2

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/vseplet/bottlenet/internal/safetensors"
)

type ggufTensor struct {
	name      string
	dims      []int64
	typ       int
	off       int64 // offset relative to dataStart
	nelem     int64
	byteSize  int64
	blckSize  int64
	typeBytes int64
}

type nvfp4Pair struct {
	raw   []byte
	scale []byte
}

// GGUFStore adapts a GGUF file to safetensors.Store + tensorSliceReader
// so the inkling2 engine can load Inkling-2-Mini GGUF models directly.
type GGUFStore struct {
	f         *os.File
	dataStart int64
	meta      map[string]any
	tensors   map[string]ggufTensor
	cfg       *Config

	// Cache last quantized NVFP4 expert slice so raw + scale reads share one dequant pass.
	expMu      sync.Mutex
	expCache   map[string]nvfp4Pair
	rawExperts bool
}

func OpenGGUF(path string) (*GGUFStore, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	setNoCache(f)

	br := bufio.NewReaderSize(f, 1<<20)
	var hdr [24]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		f.Close()
		return nil, err
	}
	if string(hdr[:4]) != "GGUF" {
		f.Close()
		return nil, fmt.Errorf("%s: not a GGUF file", path)
	}
	ver := binary.LittleEndian.Uint32(hdr[4:8])
	if ver < 2 || ver > 3 {
		f.Close()
		return nil, fmt.Errorf("%s: unsupported GGUF version %d", path, ver)
	}
	nTensors := binary.LittleEndian.Uint64(hdr[8:16])
	nKV := binary.LittleEndian.Uint64(hdr[16:24])

	g := &GGUFStore{
		f:        f,
		meta:     make(map[string]any, nKV),
		tensors:  make(map[string]ggufTensor, nTensors),
		expCache: make(map[string]nvfp4Pair),
	}

	for i := uint64(0); i < nKV; i++ {
		k, err := readGGUFStr(br)
		if err != nil {
			f.Close()
			return nil, err
		}
		var vt uint32
		if err := binary.Read(br, binary.LittleEndian, &vt); err != nil {
			f.Close()
			return nil, err
		}
		skipStrings := k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.merges" || k == "tokenizer.ggml.token_type"
		v, err := readGGUFVal(br, vt, skipStrings)
		if err != nil {
			f.Close()
			return nil, err
		}
		if !skipStrings {
			g.meta[k] = v
		}
	}

	for i := uint64(0); i < nTensors; i++ {
		name, err := readGGUFStr(br)
		if err != nil {
			f.Close()
			return nil, err
		}
		var ndim uint32
		if err := binary.Read(br, binary.LittleEndian, &ndim); err != nil {
			f.Close()
			return nil, err
		}
		dims := make([]int64, ndim)
		nelem := int64(1)
		for d := uint32(0); d < ndim; d++ {
			var dv uint64
			if err := binary.Read(br, binary.LittleEndian, &dv); err != nil {
				f.Close()
				return nil, err
			}
			dims[d] = int64(dv)
			nelem *= int64(dv)
		}
		var ttype uint32
		var off uint64
		if err := binary.Read(br, binary.LittleEndian, &ttype); err != nil {
			f.Close()
			return nil, err
		}
		if err := binary.Read(br, binary.LittleEndian, &off); err != nil {
			f.Close()
			return nil, err
		}
		blck, tsz := ggmlTypeInfo(int(ttype))
		if blck <= 0 {
			blck = 1
		}
		byteSize := (nelem / blck) * tsz
		g.tensors[name] = ggufTensor{
			name:      name,
			dims:      dims,
			typ:       int(ttype),
			off:       int64(off),
			nelem:     nelem,
			byteSize:  byteSize,
			blckSize:  blck,
			typeBytes: tsz,
		}
	}

	curPos, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		f.Close()
		return nil, err
	}
	pos := curPos - int64(br.Buffered())
	g.dataStart = (pos + 31) &^ 31
	if g.cfg, err = g.buildConfig(); err != nil {
		f.Close()
		return nil, err
	}
	return g, nil
}

func (g *GGUFStore) Close() error {
	if g.f != nil {
		return g.f.Close()
	}
	return nil
}

func (g *GGUFStore) Config() *Config { return g.cfg }

func (g *GGUFStore) SetRawExperts(raw bool) { g.rawExperts = raw }

func (g *GGUFStore) ExpertGGMLType(il int) (w13Type, w2Type int) {
	if t, ok := g.tensors[fmt.Sprintf("blk.%d.ffn_gate_up_exps.weight", il)]; ok {
		w13Type = t.typ
	}
	if t, ok := g.tensors[fmt.Sprintf("blk.%d.ffn_down_exps.weight", il)]; ok {
		w2Type = t.typ
	}
	return w13Type, w2Type
}

func (g *GGUFStore) metaInt(k string, def int) int {
	v, ok := g.meta[k]
	if !ok {
		return def
	}
	switch x := v.(type) {
	case uint32:
		return int(x)
	case int32:
		return int(x)
	case uint64:
		return int(x)
	case int64:
		return int(x)
	case []any:
		if len(x) > 0 {
			switch y := x[0].(type) {
			case int32:
				return int(y)
			case uint32:
				return int(y)
			}
		}
	}
	return def
}

func (g *GGUFStore) metaFloat(k string, def float64) float64 {
	v, ok := g.meta[k]
	if !ok {
		return def
	}
	switch x := v.(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	}
	return def
}

func (g *GGUFStore) metaBool(k string, def bool) bool {
	v, ok := g.meta[k]
	if !ok {
		return def
	}
	if b, ok := v.(bool); ok {
		return b
	}
	return def
}

func (g *GGUFStore) buildConfig() (*Config, error) {
	arch, _ := g.meta["general.architecture"].(string)
	if arch == "" {
		arch = "inkling2_loop"
	}
	p := arch + "."
	nLayers := g.metaInt(p+"block_count", 24)
	layerTypes := make([]string, nLayers)
	if arr, ok := g.meta[p+"attention.sliding_window_pattern"].([]any); ok && len(arr) == nLayers {
		for i, v := range arr {
			if b, ok := v.(bool); ok && b {
				layerTypes[i] = "hybrid_sliding"
			} else {
				layerTypes[i] = "full_attention"
			}
		}
	}

	c := &Config{
		ModelType:  arch,
		EOSTokenID: g.metaInt("tokenizer.ggml.eos_token_id", 200006),
		Text: TextConfig{
			ModelType:             arch,
			MaxLength:             g.metaInt(p+"context_length", 1048576),
			HiddenSize:            g.metaInt(p+"embedding_length", 2304),
			Layers:                nLayers,
			VocabSize:             g.metaInt(p+"vocab_size", 201024),
			UnpaddedVocabSize:     g.metaInt(p+"vocab_size_unpadded", 200058),
			Heads:                 g.metaInt(p+"attention.head_count", 24),
			KVHeads:               g.metaInt(p+"attention.head_count_kv", 8),
			HeadDim:               g.metaInt(p+"attention.key_length", 128),
			DRel:                  g.metaInt(p+"attention.relative_length", 16),
			RelExtent:             g.metaInt(p+"attention.relative_extent", 1024),
			LogScalingNFloor:      g.metaInt(p+"attention.log_scale_floor", 8192),
			LogScalingAlpha:       float32(g.metaFloat(p+"attention.log_scale_alpha", 0.1)),
			NormEps:               g.metaFloat(p+"attention.layer_norm_rms_epsilon", 1e-6),
			QKL2ClipThreshold:     float32(g.metaFloat(p+"attention.qk_clip", 22.627417)),
			RelL2ClipThreshold:    float32(g.metaFloat(p+"attention.relative_clip", 8.0)),
			LayerTypes:            layerTypes,
			SConvKernelSize:       g.metaInt(p+"shortconv.l_cache", 4),
			FinalLogitSoftcapping: float32(g.metaFloat(p+"final_logit_softcapping", 30.0)),
			SlidingWindowSize:     g.metaInt(p+"attention.sliding_window", 1024),
			AttnResBlockSize:      g.metaInt(p+"attn_res.block_size", 6),
			Experts:               g.metaInt(p+"expert_count", 128),
			ActiveExperts:         g.metaInt(p+"expert_used_count", 8),
			IntermediateSize:      g.metaInt(p+"expert_feed_forward_length", 1152),
			MoEIntermediateSize:   g.metaInt(p+"expert_feed_forward_length", 1152),
			MLPGateSoftcap:        float32(g.metaFloat(p+"activation.situ_beta", 4.0)),
			MLPUpSoftcap:          float32(g.metaFloat(p+"activation.situ_linear_beta", 25.0)),
			RouteScale:            float32(g.metaFloat(p+"expert_weights_scale", 8.0)),
			UseGateBias:           true,
			Loop: LoopConfig{
				CoreStart: g.metaInt(p+"loop.start", 6),
				CoreEnd:   g.metaInt(p+"loop.end", 18),
				NumPasses: g.metaInt(p+"loop.count", 3),
				GateRank:  g.metaInt(p+"loop.gate_rank", 64),
				IsVarLoop: g.metaBool(p+"loop.varying", false),
			},
		},
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return c, nil
}

func (g *GGUFStore) mapName(sfName string) (ggufName string, kind string, err error) {
	switch sfName {
	case "model.llm.embed.weight":
		return "token_embd.weight", "matrix", nil
	case "model.llm.embed_norm.weight":
		return "token_embd_norm.weight", "vec", nil
	case "model.llm.norm.weight":
		return "output_norm.weight", "vec", nil
	case "model.llm.unembed.weight":
		return "output.weight", "matrix", nil
	case "model.llm.attn_res.output_query":
		return "output_res_query.weight", "vec", nil
	case "model.llm.middle_cycle_cross_pass_queries":
		return "", "cross_q", nil
	case "model.llm.middle_cycle_cross_pass_kv_queries":
		return "", "cross_kv", nil
	}
	if strings.HasPrefix(sfName, "model.llm.attn_res.attn_queries.") {
		idx, _ := strconv.Atoi(strings.TrimPrefix(sfName, "model.llm.attn_res.attn_queries."))
		return fmt.Sprintf("blk.%d.attn_res_query.weight", idx+1), "vec", nil
	}
	if strings.HasPrefix(sfName, "model.llm.attn_res.mlp_queries.") {
		idx, _ := strconv.Atoi(strings.TrimPrefix(sfName, "model.llm.attn_res.mlp_queries."))
		return fmt.Sprintf("blk.%d.ffn_res_query.weight", idx), "vec", nil
	}
	if !strings.HasPrefix(sfName, "model.llm.layers.") {
		return "", "", fmt.Errorf("gguf: unknown tensor %s", sfName)
	}
	rest := strings.TrimPrefix(sfName, "model.llm.layers.")
	dot := strings.IndexByte(rest, '.')
	if dot < 0 {
		return "", "", fmt.Errorf("gguf: bad layer tensor %s", sfName)
	}
	il := rest[:dot]
	sub := rest[dot+1:]
	bp := "blk." + il + "."

	switch sub {
	case "mlp_norm.weight":
		return bp + "ffn_norm.weight", "vec", nil
	case "mlp_sconv.weight":
		return bp + "ffn_post_conv.weight", "vec", nil
	case "mlp.gate.weight":
		return bp + "ffn_gate_inp.weight", "matrix_f32", nil
	case "mlp.gate.bias":
		return bp + "exp_probs_b.bias", "vec", nil
	case "mlp.experts.w13_weight":
		return bp + "ffn_gate_up_exps.weight", "exp_raw", nil
	case "mlp.experts.w13_weight_scale":
		return bp + "ffn_gate_up_exps.weight", "exp_scale", nil
	case "mlp.experts.w13_weight_amax":
		return bp + "ffn_gate_up_exps.scale", "vec", nil
	case "mlp.experts.w13_weight_outer_scale_denominator":
		return "", "one_f32", nil
	case "mlp.experts.w2_weight":
		return bp + "ffn_down_exps.weight", "exp_raw", nil
	case "mlp.experts.w2_weight_scale":
		return bp + "ffn_down_exps.weight", "exp_scale", nil
	case "mlp.experts.w2_weight_amax":
		return bp + "ffn_down_exps.scale", "vec", nil
	case "mlp.experts.w2_weight_outer_scale_denominator":
		return "", "one_f32", nil
	case "attn_norm.weight":
		return bp + "attn_norm.weight", "vec", nil
	case "q_input_norm.weight":
		return bp + "attn_q_inp_norm.weight", "vec", nil
	case "k_input_norm.weight":
		return bp + "attn_k_inp_norm.weight", "vec", nil
	case "v_input_norm.weight":
		return bp + "attn_v_inp_norm.weight", "vec", nil
	case "attn.k_sconv.weight":
		return bp + "attn_k_conv.weight", "vec", nil
	case "attn.k_sconv.static_w":
		return bp + "attn_k_conv.weight", "conv_static", nil
	case "attn.v_sconv.weight":
		return bp + "attn_v_conv.weight", "vec", nil
	case "attn.v_sconv.static_w":
		return bp + "attn_v_conv.weight", "conv_static", nil
	case "attn.k_sconv.weight_proj":
		return bp + "attn_k_conv_proj.weight", "matrix", nil
	case "attn.v_sconv.weight_proj":
		return bp + "attn_v_conv_proj.weight", "matrix", nil
	case "attn_sconv.weight":
		return bp + "attn_post_conv.weight", "vec", nil
	case "attn.wq_du.weight":
		return bp + "attn_q.weight", "matrix", nil
	case "attn.wk_dv.weight":
		return bp + "attn_k.weight", "matrix", nil
	case "attn.wv_dv.weight":
		return bp + "attn_v.weight", "matrix", nil
	case "attn.wr_du.weight":
		return bp + "attn_rel.weight", "matrix", nil
	case "attn.wo_ud.weight":
		return bp + "attn_output.weight", "matrix", nil
	case "attn.gate_attn.weight":
		return bp + "attn_gate.weight", "matrix", nil
	case "attn.attn_sink_proj.weight":
		return bp + "attn_sink_proj.weight", "matrix", nil
	case "attn.q_l2_clip.scale":
		return bp + "attn_q_clip.weight", "vec", nil
	case "attn.rel_l2_clip.scale":
		return bp + "attn_rel_clip.weight", "vec", nil
	case "attn.rel_logits_proj.proj":
		return bp + "attn_rel_bias.weight", "rel_proj", nil
	}

	if strings.HasPrefix(sub, "controllers.") {
		parts := strings.Split(sub, ".")
		if len(parts) == 3 {
			cn := parts[1]
			if cn == "attn" {
				cn = "q"
			} else if cn == "mlp" {
				cn = "ffn"
			}
			wt := strings.TrimSuffix(parts[2], "_weight")
			return fmt.Sprintf("%sloop_%s_ctrl_%s.weight", bp, cn, wt), "matrix_f32", nil
		}
	}
	return "", "", fmt.Errorf("gguf: unknown layer tensor %s", sfName)
}

func (g *GGUFStore) Metadata(name string) (safetensors.Tensor, error) {
	gn, kind, err := g.mapName(name)
	if err != nil {
		return safetensors.Tensor{}, err
	}
	if kind == "one_f32" {
		return safetensors.Tensor{DType: "F32", Shape: []int64{1}}, nil
	}
	if kind == "cross_q" || kind == "cross_kv" {
		nCore := g.cfg.Text.Loop.CoreEnd - g.cfg.Text.Loop.CoreStart
		return safetensors.Tensor{DType: "F32", Shape: []int64{int64(nCore * 2 * g.cfg.Text.HiddenSize)}}, nil
	}
	t, ok := g.tensors[gn]
	if !ok {
		if strings.HasSuffix(gn, "_exps.scale") {
			return safetensors.Tensor{DType: "F32", Shape: []int64{int64(g.cfg.Text.Experts)}}, nil
		}
		return safetensors.Tensor{}, fmt.Errorf("gguf: missing tensor %s (%s)", name, gn)
	}
	switch kind {
	case "exp_raw", "exp_scale":
		// dims: [cols, rows, experts] -> Shape: [experts, rows, cols]
		return safetensors.Tensor{DType: "U8", Shape: []int64{t.dims[2], t.dims[1], t.dims[0]}}, nil
	case "matrix":
		return safetensors.Tensor{DType: "BF16", Shape: []int64{t.dims[1], t.dims[0]}}, nil
	case "matrix_f32":
		return safetensors.Tensor{DType: "F32", Shape: []int64{t.dims[1], t.dims[0]}}, nil
	case "rel_proj", "conv_static":
		return safetensors.Tensor{DType: "F32", Shape: []int64{t.dims[0], t.dims[1]}}, nil
	default:
		// vec: reverse dims or 1D
		shape := make([]int64, len(t.dims))
		for i := range t.dims {
			shape[i] = t.dims[len(t.dims)-1-i]
		}
		return safetensors.Tensor{DType: "F32", Shape: shape}, nil
	}
}

func (g *GGUFStore) readTensorBytes(t ggufTensor, off, size int64) ([]byte, error) {
	buf := make([]byte, size)
	if _, err := io.NewSectionReader(g.f, g.dataStart+t.off+off, size).Read(buf); err != nil && err != io.EOF {
		return nil, err
	}
	return buf, nil
}

func (g *GGUFStore) dequantTensorF32(t ggufTensor) ([]float32, error) {
	raw, err := g.readTensorBytes(t, 0, t.byteSize)
	if err != nil {
		return nil, err
	}
	out := make([]float32, t.nelem)
	if err := ggmlDequantToF32(t.typ, raw, out); err != nil {
		return nil, err
	}
	return out, nil
}

func (g *GGUFStore) ReadVector(name string, dst []byte) error {
	gn, kind, err := g.mapName(name)
	if err != nil {
		return err
	}
	if kind == "one_f32" {
		binary.LittleEndian.PutUint32(dst[:4], math.Float32bits(1.0))
		return nil
	}
	if kind == "cross_q" || kind == "cross_kv" {
		h := g.cfg.Text.HiddenSize
		out := make([]float32, 0, (g.cfg.Text.Loop.CoreEnd-g.cfg.Text.Loop.CoreStart)*2*h)
		for il := g.cfg.Text.Loop.CoreStart; il < g.cfg.Text.Loop.CoreEnd; il++ {
			t, ok := g.tensors[fmt.Sprintf("blk.%d.loop_msg_query.weight", il)]
			if !ok {
				return fmt.Errorf("missing blk.%d.loop_msg_query.weight", il)
			}
			f32, err := g.dequantTensorF32(t)
			if err != nil {
				return err
			}
			if kind == "cross_q" {
				out = append(out, f32[0*h:1*h]...)
				out = append(out, f32[3*h:4*h]...)
			} else {
				out = append(out, f32[1*h:2*h]...)
				out = append(out, f32[2*h:3*h]...)
			}
		}
		encodeF32Slice(dst, out)
		return nil
	}
	t, ok := g.tensors[gn]
	if !ok {
		if strings.HasSuffix(gn, "_exps.scale") {
			ones := make([]float32, len(dst)/4)
			for i := range ones {
				ones[i] = 1.0
			}
			encodeF32Slice(dst, ones)
			return nil
		}
		return fmt.Errorf("gguf: missing %s", gn)
	}
	f32, err := g.dequantTensorF32(t)
	if err != nil {
		return err
	}
	if kind == "rel_proj" || kind == "conv_static" {
		// GGUF stores [dims[1], dims[0]]; transpose to [dims[0], dims[1]].
		// For conv_static (global static_w), GGUF also reverses the kernel axis (d0-1-r).
		d0 := int(t.dims[0])
		d1 := int(t.dims[1])
		tr := make([]float32, len(f32))
		for e := 0; e < d1; e++ {
			for r := 0; r < d0; r++ {
				dstR := r
				if kind == "conv_static" {
					dstR = d0 - 1 - r
				}
				tr[dstR*d1+e] = f32[e*d0+r]
			}
		}
		encodeF32Slice(dst, tr)
		return nil
	}
	if kind == "matrix" {
		encodeBF16Slice(dst, f32)
		return nil
	}
	encodeF32Slice(dst, f32)
	return nil
}

func (g *GGUFStore) ReadRow(name string, row int64, dst []byte) error {
	gn, kind, err := g.mapName(name)
	if err != nil {
		return err
	}
	t, ok := g.tensors[gn]
	if !ok {
		if strings.HasSuffix(gn, "_exps.scale") {
			ones := make([]float32, len(dst)/4)
			for i := range ones {
				ones[i] = 1.0
			}
			encodeF32Slice(dst, ones)
			return nil
		}
		return fmt.Errorf("gguf: missing %s", gn)
	}
	cols := t.dims[0]
	rowBytes := (cols / t.blckSize) * t.typeBytes
	raw, err := g.readTensorBytes(t, row*rowBytes, rowBytes)
	if err != nil {
		return err
	}
	f32 := make([]float32, cols)
	if err := ggmlDequantToF32(t.typ, raw, f32); err != nil {
		return err
	}
	if kind == "matrix_f32" {
		encodeF32Slice(dst, f32)
	} else {
		encodeBF16Slice(dst, f32)
	}
	return nil
}

func (g *GGUFStore) ReadTensorAt(name string, offset int64, dst []byte) error {
	gn, kind, err := g.mapName(name)
	if err != nil {
		return err
	}
	if kind == "vec" || kind == "rel_proj" || kind == "conv_static" || kind == "cross_q" || kind == "cross_kv" || kind == "one_f32" {
		if offset != 0 {
			return fmt.Errorf("gguf: non-zero offset %d for vector %s", offset, name)
		}
		return g.ReadVector(name, dst)
	}
	t, ok := g.tensors[gn]
	if !ok {
		if strings.HasSuffix(gn, "_exps.scale") {
			ones := make([]float32, len(dst)/4)
			for i := range ones {
				ones[i] = 1.0
			}
			encodeF32Slice(dst, ones)
			return nil
		}
		return fmt.Errorf("gguf: missing %s", gn)
	}
	if kind == "matrix" || kind == "matrix_f32" {
		cols := int(t.dims[0])
		dstRowBytes := cols * 2
		if kind == "matrix_f32" {
			dstRowBytes = cols * 4
		}
		if offset%int64(dstRowBytes) != 0 || len(dst)%dstRowBytes != 0 {
			return fmt.Errorf("gguf: unaligned offset %d / len %d for %s", offset, len(dst), name)
		}
		startRow := int(offset) / dstRowBytes
		nRows := len(dst) / dstRowBytes
		rowRawBytes := (t.dims[0] / t.blckSize) * t.typeBytes
		chunkRows := 1024
		if nRows < chunkRows {
			chunkRows = nRows
		}
		f32 := make([]float32, chunkRows*cols)
		for r0 := 0; r0 < nRows; r0 += chunkRows {
			nr := chunkRows
			if r0+nr > nRows {
				nr = nRows - r0
			}
			raw, err := g.readTensorBytes(t, int64(startRow+r0)*rowRawBytes, int64(nr)*rowRawBytes)
			if err != nil {
				return err
			}
			sub := f32[:nr*cols]
			if err := ggmlDequantToF32(t.typ, raw, sub); err != nil {
				return err
			}
			if kind == "matrix_f32" {
				encodeF32Slice(dst[r0*dstRowBytes:(r0+nr)*dstRowBytes], sub)
			} else {
				encodeBF16Slice(dst[r0*dstRowBytes:(r0+nr)*dstRowBytes], sub)
			}
		}
		return nil
	}
	if kind == "exp_raw" && g.rawExperts {
		_, err := io.NewSectionReader(g.f, g.dataStart+t.off+offset, int64(len(dst))).Read(dst)
		if err == io.EOF {
			err = nil
		}
		return err
	}
	if kind == "exp_raw" || kind == "exp_scale" {
		cols := int(t.dims[0])
		rows := int(t.dims[1])
		var sliceBytes int64
		if kind == "exp_raw" {
			sliceBytes = int64(rows) * int64(cols/2)
		} else {
			sliceBytes = int64(rows) * int64(cols/16)
		}
		expertIdx := int(offset / sliceBytes)
		pair, err := g.getExpertNVFP4(gn, t, expertIdx, rows, cols)
		if err != nil {
			return err
		}
		if kind == "exp_raw" {
			copy(dst, pair.raw)
		} else {
			copy(dst, pair.scale)
		}
		return nil
	}
	return fmt.Errorf("gguf: ReadTensorAt unsupported kind %s for %s", kind, name)
}

func (g *GGUFStore) getExpertNVFP4(gn string, t ggufTensor, expertIdx, rows, cols int) (nvfp4Pair, error) {
	key := fmt.Sprintf("%s#%d", gn, expertIdx)
	g.expMu.Lock()
	if p, ok := g.expCache[key]; ok {
		delete(g.expCache, key)
		g.expMu.Unlock()
		return p, nil
	}
	g.expMu.Unlock()

	nelem := int64(rows) * int64(cols)
	sliceBytes := (nelem / t.blckSize) * t.typeBytes
	rawGGUF, err := g.readTensorBytes(t, int64(expertIdx)*sliceBytes, sliceBytes)
	if err != nil {
		return nvfp4Pair{}, err
	}
	f32 := make([]float32, nelem)
	rowRawBytes := (int64(cols) / t.blckSize) * t.typeBytes
	const nWorkers = 8
	var wg sync.WaitGroup
	wg.Add(nWorkers)
	for w := 0; w < nWorkers; w++ {
		r0 := (rows * w) / nWorkers
		r1 := (rows * (w + 1)) / nWorkers
		go func(rStart, rEnd int) {
			defer wg.Done()
			if rStart >= rEnd {
				return
			}
			_ = ggmlDequantToF32(t.typ, rawGGUF[int64(rStart)*rowRawBytes:int64(rEnd)*rowRawBytes], f32[rStart*cols:rEnd*cols])
		}(r0, r1)
	}
	wg.Wait()
	if strings.HasSuffix(gn, "ffn_gate_up_exps.weight") {
		// GGUF stores [gate(rows/2), up(rows/2)]; safetensors/inkling2 expects interleaved [gate[0], up[0], ...].
		half := rows / 2
		inter := make([]float32, nelem)
		for r := 0; r < half; r++ {
			copy(inter[(2*r)*cols:(2*r+1)*cols], f32[r*cols:(r+1)*cols])
			copy(inter[(2*r+1)*cols:(2*r+2)*cols], f32[(half+r)*cols:(half+r+1)*cols])
		}
		f32 = inter
	}
	p := quantizeNVFP4(f32, rows, cols)

	g.expMu.Lock()
	if len(g.expCache) > 16 {
		g.expCache = make(map[string]nvfp4Pair)
	}
	g.expCache[key] = p
	g.expMu.Unlock()
	return p, nil
}

func encodeF32Slice(dst []byte, src []float32) {
	for i, v := range src {
		binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(v))
	}
}

func encodeBF16Slice(dst []byte, src []float32) {
	for i, v := range src {
		b := math.Float32bits(v)
		binary.LittleEndian.PutUint16(dst[i*2:], uint16(b>>16))
	}
}

// quantizeNVFP4 packs float32 [rows, cols] into E2M1 nibbles + per-16 E4M3FN scales.
func quantizeNVFP4(src []float32, rows, cols int) nvfp4Pair {
	raw := make([]byte, rows*(cols/2))
	scale := make([]byte, rows*(cols/16))
	nWorkers := 4
	if rows < nWorkers {
		nWorkers = rows
	}
	var wg sync.WaitGroup
	wg.Add(nWorkers)
	for w := 0; w < nWorkers; w++ {
		rStart := (rows * w) / nWorkers
		rEnd := (rows * (w + 1)) / nWorkers
		go func(r0, r1 int) {
			defer wg.Done()
			for r := r0; r < r1; r++ {
				srow := src[r*cols : (r+1)*cols]
				rrow := raw[r*(cols/2) : (r+1)*(cols/2)]
				scrow := scale[r*(cols/16) : (r+1)*(cols/16)]
				for g := 0; g < cols/16; g++ {
					blk := srow[g*16 : (g+1)*16]
					maxAbs := float32(0)
					for _, v := range blk {
						if v < 0 {
							v = -v
						}
						if v > maxAbs {
							maxAbs = v
						}
					}
					scByte := encodeE4M3FN(maxAbs * (1.0 / 6.0))
					scVal := fp8Values[scByte]
					scrow[g] = scByte
					inv := float32(0)
					if scVal > 0 {
						inv = 1.0 / scVal
					}
					for j := 0; j < 8; j++ {
						q0 := quantE2M1(blk[2*j] * inv)
						q1 := quantE2M1(blk[2*j+1] * inv)
						rrow[g*8+j] = q0 | (q1 << 4)
					}
				}
			}
		}(rStart, rEnd)
	}
	wg.Wait()
	return nvfp4Pair{raw: raw, scale: scale}
}

func quantE2M1(v float32) byte {
	var sign byte
	if v < 0 {
		sign = 8
		v = -v
	}
	var code byte
	switch {
	case v < 0.25:
		code = 0
	case v < 0.75:
		code = 1
	case v < 1.25:
		code = 2
	case v < 1.75:
		code = 3
	case v < 2.5:
		code = 4
	case v < 3.5:
		code = 5
	case v < 5.0:
		code = 6
	default:
		code = 7
	}
	return sign | code
}

// O(1) positive float32 -> E4M3FN encoding.
func encodeE4M3FN(v float32) byte {
	if v <= 0 {
		return 0
	}
	if v >= 448.0 {
		return 0x7e
	}
	bits := math.Float32bits(v)
	exp := int((bits>>23)&0xff) - 127
	man := bits & 0x7fffff
	if exp < -9 {
		return 0
	}
	if exp < -6 {
		// subnormal: exp_e4m3 = 0, value = m * 2^-9
		m := int((v * 512.0) + 0.5)
		if m <= 0 {
			return 0
		}
		if m > 7 {
			return 0x08
		}
		return byte(m)
	}
	e := exp + 7
	m := int((man + (1 << 19)) >> 20)
	if m >= 8 {
		m = 0
		e++
	}
	if e > 15 {
		return 0x7e
	}
	if e == 15 && m > 6 {
		m = 6
	}
	return byte((e << 3) | m)
}

func readGGUFStr(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r, b); err != nil {
		return "", err
	}
	return string(b), nil
}

func readGGUFVal(r io.Reader, t uint32, skipStr bool) (any, error) {
	switch t {
	case 0: // UINT8
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 1: // INT8
		var v int8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 2: // UINT16
		var v uint16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 3: // INT16
		var v int16
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 4: // UINT32
		var v uint32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 5: // INT32
		var v int32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 6: // FLOAT32
		var v float32
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 7: // BOOL
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v != 0, err
	case 8: // STRING
		s, err := readGGUFStr(r)
		if skipStr {
			return nil, err
		}
		return s, err
	case 9: // ARRAY
		var et uint32
		var ln uint64
		if err := binary.Read(r, binary.LittleEndian, &et); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &ln); err != nil {
			return nil, err
		}
		if skipStr {
			for i := uint64(0); i < ln; i++ {
				if _, err := readGGUFVal(r, et, true); err != nil {
					return nil, err
				}
			}
			return nil, nil
		}
		arr := make([]any, ln)
		for i := uint64(0); i < ln; i++ {
			v, err := readGGUFVal(r, et, false)
			if err != nil {
				return nil, err
			}
			arr[i] = v
		}
		return arr, nil
	case 10: // UINT64
		var v uint64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 11: // INT64
		var v int64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	case 12: // FLOAT64
		var v float64
		err := binary.Read(r, binary.LittleEndian, &v)
		return v, err
	default:
		return nil, fmt.Errorf("unknown GGUF value type %d", t)
	}
}
