package inkling2

import (
	"encoding/json"
	"fmt"
	"os"
)

type LoopConfig struct {
	CoreStart int  `json:"core_start"`
	CoreEnd   int  `json:"core_end"`
	NumPasses int  `json:"num_passes"`
	GateRank  int  `json:"gate_rank"`
	IsVarLoop bool `json:"is_varloop"`
}

type TextConfig struct {
	ModelType              string     `json:"model_type"`
	MaxLength              int        `json:"model_max_length"`
	HiddenSize             int        `json:"hidden_size"`
	Layers                 int        `json:"num_hidden_layers"`
	VocabSize              int        `json:"vocab_size"`
	UnpaddedVocabSize      int        `json:"unpadded_vocab_size"`
	Heads                  int        `json:"num_attention_heads"`
	KVHeads                int        `json:"num_key_value_heads"`
	HeadDim                int        `json:"head_dim"`
	DRel                   int        `json:"d_rel"`
	RelExtent              int        `json:"rel_extent"`
	LogScalingNFloor       int        `json:"log_scaling_n_floor"`
	LogScalingAlpha        float32    `json:"log_scaling_alpha"`
	NormEps                float64    `json:"rms_norm_eps"`
	QKL2ClipThreshold      float32    `json:"qk_l2_clip_threshold"`
	RelL2ClipThreshold     float32    `json:"rel_l2_clip_threshold"`
	LocalLayerIDs          []int      `json:"local_layer_ids"`
	LayerTypes             []string   `json:"layer_types"`
	SConvKernelSize        int        `json:"sconv_kernel_size"`
	ConvKernelSize         int        `json:"conv_kernel_size"`
	FinalLogitSoftcapping  float32    `json:"final_logit_softcapping"`
	SlidingWindowSize      int        `json:"sliding_window_size"`
	AttnResBlockSize       int        `json:"n_layers_per_attn_res_block"`
	Experts                int        `json:"n_routed_experts"`
	ActiveExperts          int        `json:"num_experts_per_tok"`
	SharedExperts          int        `json:"n_shared_experts"`
	IntermediateSize       int        `json:"intermediate_size"`
	MoEIntermediateSize    int        `json:"moe_intermediate_size"`
	MLPGateSoftcap         float32    `json:"mlp_gate_softcap"`
	MLPUpSoftcap           float32    `json:"mlp_up_softcap"`
	RouteScale             float32    `json:"route_scale"`
	UseGateBias            bool       `json:"use_gate_bias"`
	Loop                   LoopConfig `json:"loop_config"`
}

type Config struct {
	ModelType  string     `json:"model_type"`
	EOSTokenID int        `json:"eos_token_id"`
	Text       TextConfig `json:"text_config"`
	MTP        *MTPConfig `json:"mtp_config"`
}

func LoadConfig(path string) (*Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Config
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, err
	}
	if c.Text.SConvKernelSize == 0 && c.Text.ConvKernelSize > 0 {
		c.Text.SConvKernelSize = c.Text.ConvKernelSize
	}
	if c.Text.IntermediateSize == 0 && c.Text.MoEIntermediateSize > 0 {
		c.Text.IntermediateSize = c.Text.MoEIntermediateSize
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return &c, nil
}

func (c *Config) Validate() error {
	t := c.Text
	if c.ModelType != "inkling2_loop" && c.ModelType != "inkling2" {
		return fmt.Errorf("unsupported model_type %q", c.ModelType)
	}
	if t.HiddenSize <= 0 || t.Layers <= 0 || t.Heads <= 0 || t.KVHeads <= 0 || t.Heads%t.KVHeads != 0 || t.HeadDim <= 0 {
		return fmt.Errorf("invalid hidden/attention dimensions")
	}
	if t.SConvKernelSize < 2 || t.SlidingWindowSize <= 0 || t.AttnResBlockSize <= 0 {
		return fmt.Errorf("invalid conv/window/attn_res parameters")
	}
	if t.Experts <= 0 || t.ActiveExperts <= 0 || t.ActiveExperts > t.Experts || t.IntermediateSize <= 0 {
		return fmt.Errorf("invalid MoE parameters")
	}
	if c.ModelType == "inkling2_loop" {
		l := t.Loop
		if l.NumPasses < 2 || l.CoreStart < 0 || l.CoreStart >= l.CoreEnd || l.CoreEnd > t.Layers || l.GateRank <= 0 {
			return fmt.Errorf("invalid loop_config: %+v", l)
		}
	}
	return nil
}

func (c *Config) IsLocalLayer(phys int) bool {
	if phys < len(c.Text.LayerTypes) {
		return c.Text.LayerTypes[phys] == "hybrid_sliding"
	}
	for _, id := range c.Text.LocalLayerIDs {
		if id == phys {
			return true
		}
	}
	return false
}

func (c *Config) LogicalLayers() int {
	if c.ModelType != "inkling2_loop" {
		return c.Text.Layers
	}
	l := c.Text.Loop
	return c.Text.Layers + (l.NumPasses-1)*(l.CoreEnd-l.CoreStart)
}
