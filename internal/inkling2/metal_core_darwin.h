#ifndef INKLING2_METAL_CORE_DARWIN_H
#define INKLING2_METAL_CORE_DARWIN_H

#include <stddef.h>
#include "metal_darwin.h"
#include <stdint.h>

typedef struct {
    uint64_t w13_raw;
    uint64_t w13_sc;
    uint64_t w2_raw;
    uint64_t w2_sc;
    float w13_gs;
    float w2_gs;
} GPUExpertDesc;

typedef struct {
    void *raw_buf;
    void *scale_buf;
    int rows;
    int cols;
    int kind;
    float global_scale;
} GPUMatRef;

typedef struct {
    int phys;
    int is_swa;
    int expert_kind; // 1=BF16, 2=NVFP4, 5=GGML
    int w13_ggml_type;
    int w2_ggml_type;
    int rel_limit;

    // 1D float32 weight buffers (Metal SharedBuf handles)
    void *attn_res_q_buf; // [n_q * hidden], n_q = 1 (SWA) or 3 (Global)
    int attn_res_nq;
    void *mlp_res_q_buf;  // [hidden]
    void *msg_q_buf;      // [4 * hidden]

    void *norm_buf;       // SWA: attn_norm [hidden]
    void *q_norm_buf;     // Global: q_norm [hidden]
    void *k_norm_buf;     // Global: k_norm [hidden]
    void *v_norm_buf;     // Global: v_norm [hidden]
    void *q_clip_buf;     // [heads*head_dim] or NULL
    void *rel_clip_buf;   // [heads*d_rel] or NULL
    void *rel_proj_buf;   // [rel_limit*d_rel] or NULL
    void *k_conv_w_buf;
    void *v_conv_w_buf;
    void *attn_conv_w_buf;
    void *mlp_norm_buf;
    void *mlp_conv_w_buf;
    void *router_bias_buf; // [experts] or NULL

    // 2D weight matrices
    GPUMatRef q_packed;
    GPUMatRef k_packed; // Global only
    GPUMatRef v_packed; // Global only
    GPUMatRef wo;
    GPUMatRef router;
    GPUMatRef ctrl_down[4];
    GPUMatRef ctrl_gain[4];
    GPUMatRef ctrl_forget[4];

    // Indirect expert table (GPUExpertDesc[n_experts] in Metal SharedBuf)
    void *expert_table_buf;
} GPUCoreLayer;

typedef struct {
    void *k_conv_hist;    // [(K-1)*kv_dim] float32 SharedBuf
    void *v_conv_hist;    // [(K-1)*kv_dim] float32 SharedBuf
    void *attn_conv_hist; // [(K-1)*hidden] float32 SharedBuf
    void *mlp_conv_hist;  // [(K-1)*hidden] float32 SharedBuf
    void *kv_k_buf;       // BF16 or Q4_0 SharedBuf
    void *kv_v_buf;       // BF16 or Q4_0 SharedBuf
    int is_q4;
    int kv_q4_bytes;
} GPUCoreSlot;

typedef struct {
    int hidden;
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int sconv_k;
    int window;
    int attn_res_block_size;
    int experts;
    int active_experts;
    int inter;
    int core_start;
    int core_end;
    int num_passes;
    int total_layers;
    float norm_eps;
    float qk_l2_clip;
    float rel_l2_clip;
    float gate_beta;
    float up_beta;
    float route_scale;
} GPUCoreConfig;

void metal_core_set_ggml_source(const char *src);
int metal_core_init(void);
int metal_core_run_passes(const GPUCoreConfig *cfg,
                          const GPUCoreLayer *layers,   // length = core_end - core_start
                          const GPUCoreSlot *slots,     // length = num_passes * (core_end - core_start)
                          void **expert_res_handles,    // all resident expert MTLBuffers for useResources
                          int n_expert_res,
                          const float *cur_in,          // [hidden]
                          const float *prelude_blocks,  // [n_prelude_blocks * hidden]
                          int n_prelude_blocks,
                          int pos,
                          float tau,
                          float *cur_out,               // [hidden]
                          float *blocks_out,            // [out_n_blocks * hidden]
                          int *out_n_blocks,
                          float *cap23_out,             // [hidden] or NULL
                          float *cap41_out);            // [hidden] or NULL

int metal_core_run_linear_layers(const GPUCoreConfig *cfg,
                                 const GPUCoreLayer *layers,   // length = n_layers
                                 const GPUCoreSlot *slots,     // length = n_layers
                                 int n_layers,
                                 void **expert_res_handles,
                                 int n_expert_res,
                                 const float *cur_in,          // [hidden]
                                 const float *blocks_in,       // [n_blocks_in * hidden]
                                 int n_blocks_in,
                                 int pos,
                                 float tau,
                                 float *cur_out,               // [hidden]
                                 float *blocks_out,            // [out_n_blocks * hidden]
                                 int *out_n_blocks);

// Batch core layer. Each token runs the fused decode encoders, including
// indirect MoE, in order. curs come back after the MLP short-conv residual.
// Returns 0 without submitting on bad args.
int metal_core_batch_fail(void);
int metal_core_pre_moe(const GPUCoreConfig *cfg,
                       const GPUCoreLayer *layer,
                       const GPUCoreSlot *slot,
                       void **expert_res_handles,
                       int n_expert_res,
                       int n_tok,
                       int pos0,
                       const float *taus,
                       float *curs,
                       float *blocks,
                       int *n_blocks,
                       const float *banks,
                       int n_bank,
                       const float *bank_out,
                       float *normed,
                       int *ids,
                       float *weights);
int metal_core_post_moe(const GPUCoreConfig *cfg,
                        void *mlp_conv_w,
                        void *mlp_conv_hist,
                        int n_tok,
                        float *curs,
                        const float *moe);

int metal_core_pipe_begin(const GPUCoreConfig *cfg, int n_tok, const float *curs, int n_blocks, const float *blocks);
void metal_core_pipe_save_prelude(void);
void metal_core_pipe_next_pass(int push_bank);
void metal_core_pipe_end(float *curs, int *out_n_blocks, float *blocks);
int metal_core_pipe_pre_moe(const GPUCoreConfig *cfg,
                            const GPUCoreLayer *layer,
                            const GPUCoreSlot *slot,
                            int n_tok,
                            int pos0,
                            const float *taus,
                            int has_msg,
                            int *ids,
                            float *weights);
void metal_core_pipe_ptrs(void **buf_out, size_t *norm_off, size_t *moe_off, size_t *cur_in_off, size_t *cur_out_off, float **norm_ptr, float **moe_ptr);
void metal_core_pipe_flip_cur(void);
int metal_core_pipe_post_moe(const GPUCoreConfig *cfg, void *mlp_conv_w, void *mlp_conv_hist, int n_tok);
void metal_core_encode_post_moe_ext(void *enc_ptr, const GPUCoreConfig *cfg, void *mlp_conv_w, void *mlp_conv_hist, int n_tok, void *buf_ptr, size_t cur_in_off, size_t moe_off, size_t cur_out_off);
int metal_core_pipe_run_moe_post(const GPUCoreConfig *cfg,
                                 void *mlp_conv_w,
                                 void *mlp_conv_hist,
                                 const MetalGGUFExpert *experts,
                                 int n_exp,
                                 int n_tok,
                                 const int *tok_pos,
                                 const float *tok_wt);
int metal_core_pipe_run_layers(const GPUCoreConfig *cfg,
                               const GPUCoreLayer *layers,
                               const GPUCoreSlot *slots,
                               int n_layers,
                               void **expert_res_handles,
                               int n_expert_res,
                               int n_tok,
                               int pos0,
                               const float *taus,
                               int has_msg);

int metal_outer_attn_router(const GPUCoreConfig *cfg,
                            const GPUCoreLayer *L,
                            const GPUCoreSlot *S,
                            const float *cur_in,
                            const float *blocks_in,
                            int n_blocks_in,
                            int pos,
                            float tau,
                            float *ffn_inp_out,         // [hidden]
                            float *normed_mlp_out,      // [hidden]
                            float *pushed_block_out,    // [hidden] if phys%block_size==0
                            int *ids_out,               // [active_experts]
                            float *weights_out);        // [active_experts]

#endif
