#ifndef INKLING2_METAL_DARWIN_H
#define INKLING2_METAL_DARWIN_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    void *raw_buf;
    void *scale_buf;
    const float *x;
    float *out;
    int rows;
    int cols;
    int kind;
    float global_scale;
} MetalMatJob;

typedef struct {
    void *w13_raw;
    void *w13_scale;
    float w13_gs;
    void *w2_raw;
    void *w2_scale;
    float w2_gs;
    int kind;
    int w13_ggml_type;
    int w2_ggml_type;
} MetalMoEExpert;

void metal_set_ggml_source(const char *src);
int metal_init(const float *fp8_lut, const float *e2m1_lut, const float *ue8m0_lut);
void *metal_alloc_buf(size_t size, void **out_contents);
void metal_free_buf(void *buf_handle);
int metal_run_batch(const MetalMatJob *jobs, int n_jobs);
int metal_run_mat_multi(void *raw_buf, void *scale_buf, int rows, int cols, int kind, float gs,
                        const float **xs, float **outs, int n_batch);
int metal_run_q8_gemm(void *raw_buf, void *scale_buf, int rows, int cols,
                      const float **xs, float **outs, int n_batch);

typedef struct {
    void *w13_raw;
    void *w13_scale;
    float w13_gs;
    void *w2_raw;
    void *w2_scale;
    float w2_gs;
    int kind;
    int nb;
    int tok_idx[8];
    float wt[8];
} MetalVerifyExpert;

int metal_run_moe_verify(const MetalVerifyExpert *experts, int n_exp,
                         const float **xs, float **outs, int n_tok,
                         int hidden, int inter, float gate_beta, float up_beta);

#define METAL_GGUF_NB_MAX 1024

typedef struct {
    void *w13_raw;
    void *w13_scale;
    void *w2_raw;
    void *w2_scale;
    float w13_gs;
    float w2_gs;
    int nb;
    int tok_idx[METAL_GGUF_NB_MAX];
    float wt[METAL_GGUF_NB_MAX];
} MetalNVFP4Expert;

int metal_run_moe_nvfp4(const MetalNVFP4Expert *experts, int n_exp,
                        const float **xs, float **outs, int n_tok,
                        int hidden, int inter, float gate_beta, float up_beta,
                        const int *tok_pos, const float *tok_wt, int k);

typedef struct {
    void *w13_raw;
    void *w2_raw;
    float w13_gs;
    float w2_gs;
    int w13_type;
    int w2_type;
    int nb;
    int tok_idx[METAL_GGUF_NB_MAX];
    float wt[METAL_GGUF_NB_MAX];
} MetalGGUFExpert;

int metal_run_moe_gguf(const MetalGGUFExpert *experts, int n_exp,
                       const float **xs, float **outs, int n_tok,
                       int hidden, int inter, float gate_beta, float up_beta,
                       const int *tok_pos, const float *tok_wt, int k);

int metal_run_moe_gguf_pipe(const MetalGGUFExpert *experts, int n_exp,
                            void *pipe_buf, size_t norm_off, size_t moe_off,
                            int n_tok, int hidden, int inter, float gate_beta, float up_beta,
                            const int *tok_pos, const float *tok_wt, int k,
                            void (*post_fn)(void *enc, void *ctx), void *post_ctx);

// Batched attention: n_q queries against one KV cache. Q4 (global) or BF16 (SWA).
// Outputs are already multiplied by sigmoid(gate). Returns 0 if the GPU path
// cannot run (caller falls back to the CPU step).
int metal_run_attn_batch(const float **qs, const float **rs, const float **sinks, const float **gates,
                         float **outs, const float *rel_proj, int rel_limit, int d_rel,
                         void *k_buf, void *v_buf, int is_q4,
                         int n_q, int heads, int kv_heads, int head_dim,
                         int is_swa, int window, int base_pos, float inv_sqrt_d);
int metal_run_moe_batch(const MetalMoEExpert *experts, int k,
                        const float *x, const float *weights, float *out,
                        int hidden, int inter, float gate_beta, float up_beta);
int metal_run_attn_and_wo(const float *q, const float *r, const float *sinks, const float *gate,
                          const float *rel_proj, int rel_limit, int d_rel,
                          void *k_buf, void *v_buf,
                          void *wo_raw_buf, int wo_rows, int wo_cols, int wo_kind, float wo_gs,
                          float *wo_out,
                          int heads, int kv_heads, int head_dim,
                          int is_swa, int window, int pos, int start_pos, float inv_sqrt_d);

uint64_t metal_buf_gpu_addr(void *buf_handle);

#endif
