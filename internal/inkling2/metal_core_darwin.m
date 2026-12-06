//go:build darwin && arm64 && cgo

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <string.h>
#include "metal_darwin.h"
#include "metal_core_darwin.h"

extern id<MTLDevice> metal_get_device(void);
extern id<MTLCommandQueue> metal_get_queue(void);
extern id<MTLBuffer> metal_get_fp8_lut(void);
extern id<MTLBuffer> metal_get_ue8m0_lut(void);
extern id<MTLComputePipelineState> metal_get_situ_pso(void);
extern id<MTLComputePipelineState> metal_get_situ_ind_pso(void);
extern id<MTLComputePipelineState> metal_get_mm32_pso(int ggml_type);
extern id<MTLComputePipelineState> metal_get_mm64_pso(int ggml_type);
extern id<MTLComputePipelineState> metal_get_moe_reduce_pso(void);
extern id<MTLBuffer> metal_get_gguf_scratch_buf(size_t need);
extern id<MTLComputePipelineState> metal_get_wsum_pso(void);
extern id<MTLComputePipelineState> metal_get_attn_pso(void);
extern void metal_encode_matvec_ext(id<MTLComputeCommandEncoder> enc,
                                    void *raw_h, void *scale_h,
                                    id<MTLBuffer> x_buf, size_t x_off,
                                    id<MTLBuffer> out_buf, size_t out_off,
                                    int rows, int cols, int kind, float gs);
extern void metal_encode_matvec_rows_ext(id<MTLComputeCommandEncoder> enc,
                                         void *raw_h, void *scale_h,
                                         id<MTLBuffer> x_buf, size_t x_off,
                                         id<MTLBuffer> out_buf, size_t out_off,
                                         int row0, int rows, int cols, int kind, float gs);
extern void metal_encode_q8_gemm_ext(id<MTLComputeCommandEncoder> enc,
                                     void *raw_h, void *scale_h,
                                     id<MTLBuffer> x_buf, size_t x_off,
                                     id<MTLBuffer> out_buf, size_t out_off,
                                     int rows, int cols, int nb);
extern void metal_encode_q8_gemm_slice_ext(id<MTLComputeCommandEncoder> enc,
                                          void *raw_h, void *scale_h,
                                          id<MTLBuffer> x_buf, size_t x_off,
                                          id<MTLBuffer> out_buf, size_t out_off,
                                          int rows, int dot_cols, int nb, int row_stride, int col0, int accumulate);
extern void metal_encode_bf16_multi_ext(id<MTLComputeCommandEncoder> enc,
                                        void *raw_h,
                                        id<MTLBuffer> x_buf, size_t x_off,
                                        id<MTLBuffer> out_buf, size_t out_off,
                                        int rows, int cols, int nb);
extern void metal_encode_attn_batch_ext(id<MTLComputeCommandEncoder> enc,
                                        id<MTLBuffer> q, size_t q_off,
                                        id<MTLBuffer> r, size_t r_off,
                                        id<MTLBuffer> sinks, size_t s_off,
                                        id<MTLBuffer> gate, size_t g_off,
                                        id<MTLBuffer> rel,
                                        id<MTLBuffer> k, id<MTLBuffer> v,
                                        id<MTLBuffer> out, size_t out_off,
                                        int heads, int kv_heads, int head_dim, int d_rel, int rel_limit,
                                        int is_swa, int window, int base_pos, int n_q,
                                        float inv_sqrt_d, int is_q4);

static id<MTLComputePipelineState> g_cp_rms = nil;
static id<MTLComputePipelineState> g_cp_rms_cur = nil;
static id<MTLComputePipelineState> g_cp_rms3 = nil;
static id<MTLComputePipelineState> g_cp_attn_res = nil;
static id<MTLComputePipelineState> g_cp_loop_comb = nil;
static id<MTLComputePipelineState> g_cp_loop_up = nil;
static id<MTLComputePipelineState> g_cp_loop_up_batch = nil;
static id<MTLComputePipelineState> g_cp_loop_f32 = nil;
static id<MTLComputePipelineState> g_cp_loop_f32_down = nil;
static id<MTLComputePipelineState> g_cp_loop_f32_up = nil;
static id<MTLComputePipelineState> g_cp_f32_gemm = nil;
static id<MTLComputePipelineState> g_cp_sconv = nil;
static id<MTLComputePipelineState> g_cp_sconv_batch = nil;
static id<MTLComputePipelineState> g_cp_l2_batch = nil;
static id<MTLComputePipelineState> g_cp_kv_bf16_batch = nil;
static id<MTLComputePipelineState> g_cp_kv_q4_batch = nil;
static id<MTLComputePipelineState> g_cp_pack = nil;
static id<MTLComputePipelineState> g_cp_mlp_res = nil;
static id<MTLComputePipelineState> g_cp_bank_msg = nil;
static id<MTLComputePipelineState> g_cp_route_batch = nil;
static id<MTLComputePipelineState> g_cp_moe_prep = nil;
static id<MTLComputePipelineState> g_cp_moe_gather = nil;
static id<MTLComputePipelineState> g_cp_l2clip = nil;
static id<MTLComputePipelineState> g_cp_kv_bf16 = nil;
static id<MTLComputePipelineState> g_cp_kv_q4 = nil;
static id<MTLComputePipelineState> g_cp_q4_attn = nil;
static id<MTLComputePipelineState> g_cp_q4_attn_split = nil;
static id<MTLComputePipelineState> g_cp_q4_attn_reduce = nil;
static id<MTLComputePipelineState> g_cp_add = nil;
static id<MTLComputePipelineState> g_cp_copy = nil;
static id<MTLComputePipelineState> g_cp_route = nil;
static id<MTLComputePipelineState> g_cp_nvfp4_ind = nil;
static id<MTLComputePipelineState> g_cp_bf16_ind = nil;
static id<MTLComputePipelineState> g_cp_ggml_ind[64];
static NSString *g_core_ggml_src = nil;

void metal_core_set_ggml_source(const char *src) {
    if (src) {
        g_core_ggml_src = [NSString stringWithUTF8String:src];
    }
}
static id<MTLBuffer> g_ws_buf = nil;
static id<MTLBuffer> g_batch_buf = nil;
static size_t g_batch_cap = 0;
static int g_batch_fail = 0;
static id<MTLBuffer> g_dummy_buf = nil;
static id<MTLResource> __unsafe_unretained *g_res_cache = NULL;
static int g_res_cache_cap = 0;
static int g_core_ready = 0;

static NSString *const kCoreMetalSource = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant half kE2M1_H[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
   -0.0h,-0.5h,-1.0h,-1.5h,-2.0h,-3.0h,-4.0h,-6.0h
};

struct RMSParams {
    int dim;
    int has_w;
    float eps;
};

kernel void gpu_rms_norm(
    device const float *x [[buffer(0)]],
    device const float *w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RMSParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    int dim = p.dim;
    device const float *xv = x + (size_t)tg_id * dim;
    device float *ov = out + (size_t)tg_id * dim;
    float ss = 0.0f;
    for (int i = (int)tid; i < dim; i += 256) {
        float v = xv[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) tg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) tg_sum[0] = rsqrt(tot / float(dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    if (p.has_w) {
        for (int i = (int)tid; i < dim; i += 256) {
            ov[i] = xv[i] * inv * w[i];
        }
    } else {
        for (int i = (int)tid; i < dim; i += 256) {
            ov[i] = xv[i] * inv;
        }
    }
}

struct RMSCurParams {
    int n_blocks;
    int dim;
    float eps;
};

// Normalizes [blocks[0..n_blocks-1], cur] into normed[0..n_blocks] in one dispatch (no cur copy).
kernel void gpu_rms_norm_with_cur(
    device const float *blocks [[buffer(0)]],
    device const float *cur [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RMSCurParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    int dim = p.dim;
    device const float *xv = ((int)tg_id < p.n_blocks) ? (blocks + (size_t)tg_id * dim) : cur;
    device float *ov = out + (size_t)tg_id * dim;
    float ss = 0.0f;
    for (int i = (int)tid; i < dim; i += 256) {
        float v = xv[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) tg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) tg_sum[0] = rsqrt(tot / float(dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (int i = (int)tid; i < dim; i += 256) {
        ov[i] = xv[i] * inv;
    }
}

struct RMS3Params {
    int dim;
    int shared_w;
    float eps;
};

// Normalizes 3 vectors (inQ, inK, inV) with (wQ, wK, wV) in ONE dispatch of 3 threadgroups.
kernel void gpu_rms_norm3(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *w0 [[buffer(3)]],
    device const float *w1 [[buffer(4)]],
    device const float *w2 [[buffer(5)]],
    device float *out_base [[buffer(6)]],
    constant RMS3Params &p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    int dim = p.dim;
    device const float *xv = (tg_id == 0) ? x0 : ((tg_id == 1) ? x1 : x2);
    device const float *wv = p.shared_w ? w0 : ((tg_id == 0) ? w0 : ((tg_id == 1) ? w1 : w2));
    device float *ov = out_base + (size_t)tg_id * dim;
    float ss = 0.0f;
    for (int i = (int)tid; i < dim; i += 256) {
        float v = xv[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) tg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) tg_sum[0] = rsqrt(tot / float(dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = tg_sum[0];
    for (int i = (int)tid; i < dim; i += 256) {
        ov[i] = xv[i] * inv * wv[i];
    }
}

struct AttnResParams {
    int n_states;
    int dim;
    float scale;
};

kernel void gpu_attn_res_mix(
    device const float *normed [[buffer(0)]],
    device const float *queries [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant AttnResParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    threadgroup float weights[16];
    int dim = p.dim;
    int n_states = p.n_states;
    device const float *q = queries + (size_t)tg_id * dim;
    for (int s = 0; s < n_states; s++) {
        device const float *st = normed + (size_t)s * dim;
        float dot = 0.0f;
        for (int d = (int)tid; d < dim; d += 256) {
            dot = fma(st[d], q[d], dot);
        }
        dot = simd_sum(dot);
        if (lane == 0) tg_sum[sg_id] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0) weights[s] = tot * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; s++) {
            if (weights[s] > mx) mx = weights[s];
        }
        float den = 0.0f;
        for (int s = 0; s < n_states; s++) {
            weights[s] = exp(weights[s] - mx);
            den += weights[s];
        }
        float inv_den = 1.0f / den;
        for (int s = 0; s < n_states; s++) {
            weights[s] *= inv_den;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *ov = out + (size_t)tg_id * dim;
    for (int d = (int)tid; d < dim; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < n_states; s++) {
            acc = fma(weights[s], normed[(size_t)s * dim + d], acc);
        }
        ov[d] = acc;
    }
}

kernel void gpu_loop_ctrl_combine(
    device const float *cur [[buffer(0)]],
    device const float *msg [[buffer(1)]],
    device const float *gain [[buffer(2)]],
    device const float *forget [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant int &dim [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= dim) return;
    float g = tanh(gain[gid]);
    float f = tanh(forget[gid]);
    out[gid] = (1.0f - f) * cur[gid] + g * msg[gid];
}

struct LoopUpParams {
    int dim;
    int rank;
};

// Fused BF16 Gain*gate + Forget*gate + tanh combine in ONE kernel (replaces 3 dispatches!).
kernel void gpu_loop_ctrl_up_combine(
    device const ushort *gain_w [[buffer(0)]],
    device const ushort *forget_w [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    device const float *cur [[buffer(3)]],
    device const float *msg [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant LoopUpParams &p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_gate[256];
    int rank = p.rank;
    for (int j = (int)tid; j < rank; j += 128) {
        tg_gate[j] = gate[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.dim) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.dim);

    device const ushort *gw0 = gain_w + (size_t)r0 * rank;
    device const ushort *gw1 = has_r1 ? (gain_w + (size_t)r1 * rank) : gw0;
    device const ushort *fw0 = forget_w + (size_t)r0 * rank;
    device const ushort *fw1 = has_r1 ? (forget_w + (size_t)r1 * rank) : fw0;

    float g0 = 0.0f, g1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
    for (int j = (int)lane; j < rank; j += 32) {
        float x = tg_gate[j];
        g0 = fma(as_type<float>(uint(gw0[j]) << 16), x, g0);
        f0 = fma(as_type<float>(uint(fw0[j]) << 16), x, f0);
        if (has_r1) {
            g1 = fma(as_type<float>(uint(gw1[j]) << 16), x, g1);
            f1 = fma(as_type<float>(uint(fw1[j]) << 16), x, f1);
        }
    }
    g0 = simd_sum(g0);
    f0 = simd_sum(f0);
    g1 = simd_sum(g1);
    f1 = simd_sum(f1);
    if (lane == 0) {
        out[r0] = (1.0f - tanh(f0)) * cur[r0] + tanh(g0) * msg[r0];
        if (has_r1) out[r1] = (1.0f - tanh(f1)) * cur[r1] + tanh(g1) * msg[r1];
    }
}

kernel void gpu_loop_ctrl_up_batch(
    device const ushort *gain_w [[buffer(0)]],
    device const ushort *forget_w [[buffer(1)]],
    device const float *gate_base [[buffer(2)]],
    device const float *cur_base [[buffer(3)]],
    device const float *msg_base [[buffer(4)]],
    device float *out_base [[buffer(5)]],
    constant LoopUpParams &p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int tok = (int)tg_pos.y;
    int tg_id = (int)tg_pos.x;
    device const float *gate = gate_base + (size_t)tok * p.rank;
    device const float *cur = cur_base + (size_t)tok * p.dim;
    device const float *msg = msg_base + (size_t)tok * p.dim;
    device float *out = out_base + (size_t)tok * p.dim;
    threadgroup float tg_gate[256];
    int rank = p.rank;
    for (int j = (int)tid; j < rank; j += 128) {
        tg_gate[j] = gate[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.dim) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.dim);
    device const ushort *gw0 = gain_w + (size_t)r0 * rank;
    device const ushort *gw1 = has_r1 ? (gain_w + (size_t)r1 * rank) : gw0;
    device const ushort *fw0 = forget_w + (size_t)r0 * rank;
    device const ushort *fw1 = has_r1 ? (forget_w + (size_t)r1 * rank) : fw0;
    float g0 = 0.0f, g1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
    for (int j = (int)lane; j < rank; j += 32) {
        float x = tg_gate[j];
        g0 = fma(as_type<float>(uint(gw0[j]) << 16), x, g0);
        f0 = fma(as_type<float>(uint(fw0[j]) << 16), x, f0);
        if (has_r1) {
            g1 = fma(as_type<float>(uint(gw1[j]) << 16), x, g1);
            f1 = fma(as_type<float>(uint(fw1[j]) << 16), x, f1);
        }
    }
    g0 = simd_sum(g0);
    f0 = simd_sum(f0);
    g1 = simd_sum(g1);
    f1 = simd_sum(f1);
    if (lane == 0) {
        out[r0] = (1.0f - tanh(f0)) * cur[r0] + tanh(g0) * msg[r0];
        if (has_r1) out[r1] = (1.0f - tanh(f1)) * cur[r1] + tanh(g1) * msg[r1];
    }
}

struct LoopF32Params {
    int dim;
    int rank;
    float eps;
};

kernel void gpu_loop_ctrl_f32_batch(
    device const float *down [[buffer(0)]],
    device const float *gain [[buffer(1)]],
    device const float *forget [[buffer(2)]],
    device const float *cur_base [[buffer(3)]],
    device const float *msg_base [[buffer(4)]],
    device float *out_base [[buffer(5)]],
    constant LoopF32Params &p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int dim = p.dim;
    int rank = p.rank;
    device const float *cur = cur_base + (size_t)tg_id * dim;
    device const float *msg = msg_base + (size_t)tg_id * dim;
    device float *out = out_base + (size_t)tg_id * dim;
    threadgroup float tg_sum[8];
    threadgroup float gate[64];
    float ss_c = 0.0f, ss_m = 0.0f;
    for (int i = (int)(sg_id * 32 + lane); i < dim; i += 256) {
        float cv = cur[i];
        float mv = msg[i];
        ss_c = fma(cv, cv, ss_c);
        ss_m = fma(mv, mv, ss_m);
    }
    ss_c = simd_sum(ss_c);
    ss_m = simd_sum(ss_m);
    if (lane == 0) tg_sum[sg_id] = ss_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) tg_sum[0] = rsqrt(tot / float(dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_c = tg_sum[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) tg_sum[sg_id] = ss_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) tg_sum[0] = rsqrt(tot / float(dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_m = tg_sum[0];
    for (int r = (int)sg_id; r < rank; r += 8) {
        device const float *row = down + (size_t)r * (2 * dim);
        float a = 0.0f;
        for (int c = (int)lane; c < dim; c += 32) {
            a = fma(row[c], cur[c] * inv_c, a);
        }
        for (int c = (int)lane; c < dim; c += 32) {
            a = fma(row[dim + c], msg[c] * inv_m, a);
        }
        a = simd_sum(a);
        if (lane == 0) gate[r] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int base = 0; base < dim; base += 16) {
        int o0 = base + (int)sg_id * 2;
        int o1 = o0 + 1;
        if (o0 >= dim) break;
        bool has_o1 = o1 < dim;
        device const float *gw0 = gain + (size_t)o0 * rank;
        device const float *gw1 = has_o1 ? (gain + (size_t)o1 * rank) : gw0;
        device const float *fw0 = forget + (size_t)o0 * rank;
        device const float *fw1 = has_o1 ? (forget + (size_t)o1 * rank) : fw0;
        float g0 = 0.0f, g1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
        for (int j = (int)lane; j < rank; j += 32) {
            float x = gate[j];
            g0 = fma(gw0[j], x, g0);
            f0 = fma(fw0[j], x, f0);
            if (has_o1) {
                g1 = fma(gw1[j], x, g1);
                f1 = fma(fw1[j], x, f1);
            }
        }
        g0 = simd_sum(g0);
        f0 = simd_sum(f0);
        g1 = simd_sum(g1);
        f1 = simd_sum(f1);
        if (lane == 0) {
            out[o0] = (1.0f - tanh(f0)) * cur[o0] + tanh(g0) * msg[o0];
            if (has_o1) out[o1] = (1.0f - tanh(f1)) * cur[o1] + tanh(g1) * msg[o1];
        }
    }
}

struct LoopF32TileParams {
    int dim;
    int rank;
    int n_tok;
};

kernel void gpu_loop_ctrl_f32_down(
    device const float *down [[buffer(0)]],
    device const float *rms_a [[buffer(1)]],
    device const float *rms_b [[buffer(2)]],
    device float *gate [[buffer(3)]],
    constant LoopF32TileParams &p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)tg_pos.x * 8;
    int t0 = (int)tg_pos.y * 16;
    if (r0 >= p.rank || t0 >= p.n_tok) return;
    int nt = p.n_tok - t0;
    if (nt > 16) nt = 16;
    int dim = p.dim;
    int tid = (int)(sg_id * 32 + lane);

    threadgroup half wtile[8][32];
    threadgroup half xtile[32][16];
    threadgroup float cs[4][2][64];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    int row_local = tid >> 4;   // 0..7
    int w_sub = (tid & 15) * 2; // 0..30 (2 floats per thread -> 32 cols)
    int x_bi = tid >> 3;        // 0..15 (token)
    int x_sub = (tid & 7) * 4;  // 0..28 (4 floats per thread -> 32 cols)
    bool r_valid = (r0 + row_local) < p.rank;
    bool x_valid = x_bi < nt;
    device const float *wrow0 = down + (size_t)(r_valid ? (r0 + row_local) : (p.rank - 1)) * (size_t)(2 * dim);
    device const float *wrow1 = wrow0 + dim;
    device const float *xa = rms_a + (size_t)(t0 + (x_valid ? x_bi : 0)) * (size_t)dim;
    device const float *xb = rms_b + (size_t)(t0 + (x_valid ? x_bi : 0)) * (size_t)dim;

    for (int k0 = 0; k0 < dim; k0 += 32) {
        // First half: down[0:dim] * rms_a
        float2 wv = (r_valid && k0 + w_sub + 1 < dim) ? *(device const float2 *)(wrow0 + k0 + w_sub) : float2(0.0f);
        wtile[row_local][w_sub + 0] = half(wv.x);
        wtile[row_local][w_sub + 1] = half(wv.y);
        float4 xv = (x_valid && k0 + x_sub + 3 < dim) ? *(device const float4 *)(xa + k0 + x_sub) : float4(0.0f);
        xtile[x_sub + 0][x_bi] = half(xv.x);
        xtile[x_sub + 1][x_bi] = half(xv.y);
        xtile[x_sub + 2][x_bi] = half(xv.z);
        xtile[x_sub + 3][x_bi] = half(xv.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            int ki = (int)sg_id; // split 32 cols across 4 simdgroups (8 cols each)
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma, &wtile[0][ki * 8], 32, 0, false);
            simdgroup_load(mb0, &xtile[ki * 8][0], 16, 0, false);
            simdgroup_load(mb1, &xtile[ki * 8][8], 16, 0, false);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Second half: down[dim:2*dim] * rms_b
        wv = (r_valid && k0 + w_sub + 1 < dim) ? *(device const float2 *)(wrow1 + k0 + w_sub) : float2(0.0f);
        wtile[row_local][w_sub + 0] = half(wv.x);
        wtile[row_local][w_sub + 1] = half(wv.y);
        xv = (x_valid && k0 + x_sub + 3 < dim) ? *(device const float4 *)(xb + k0 + x_sub) : float4(0.0f);
        xtile[x_sub + 0][x_bi] = half(xv.x);
        xtile[x_sub + 1][x_bi] = half(xv.y);
        xtile[x_sub + 2][x_bi] = half(xv.z);
        xtile[x_sub + 3][x_bi] = half(xv.w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            int ki = (int)sg_id;
            simdgroup_half8x8 ma, mb0, mb1;
            simdgroup_load(ma, &wtile[0][ki * 8], 32, 0, false);
            simdgroup_load(mb0, &xtile[ki * 8][0], 16, 0, false);
            simdgroup_load(mb1, &xtile[ki * 8][8], 16, 0, false);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, cs[sg_id][0], 8, 0, false);
    simdgroup_store(acc1, cs[sg_id][1], 8, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads = 8 rows * 16 tokens
    int rr = tid >> 4;
    int bi = tid & 15;
    if (r0 + rr < p.rank && bi < nt) {
        int panel = bi >> 3;
        int col = bi & 7;
        int idx = rr * 8 + col;
        float sum = cs[0][panel][idx] + cs[1][panel][idx] + cs[2][panel][idx] + cs[3][panel][idx];
        gate[(size_t)(t0 + bi) * (size_t)p.rank + (size_t)(r0 + rr)] = sum;
    }
}

kernel void gpu_loop_ctrl_f32_up(
    device const float *gain [[buffer(0)]],
    device const float *forget [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    device const float *cur [[buffer(3)]],
    device const float *msg [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant LoopF32TileParams &p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)tg_pos.x * 32;
    int t0 = (int)tg_pos.y * 32;
    if (r0 >= p.dim || t0 >= p.n_tok) return;
    int nt = p.n_tok - t0;
    if (nt > 32) nt = 32;
    int npanels = (nt + 7) >> 3;
    int rank = p.rank;
    int dim = p.dim;
    int tid = (int)(sg_id * 32 + lane);

    threadgroup half gwtile[32][64];
    threadgroup half fwtile[32][64];
    threadgroup half gttile[64][32];
    threadgroup float csg[4][4][64];
    threadgroup float csf[4][4][64];

    int r_loc = tid >> 2;        // 0..31
    int c0 = (tid & 3) * 16;     // 0, 16, 32, 48
    bool r_ok = (r0 + r_loc) < dim;
    device const float *gw = gain + (size_t)(r_ok ? (r0 + r_loc) : (dim - 1)) * (size_t)rank;
    device const float *fw = forget + (size_t)(r_ok ? (r0 + r_loc) : (dim - 1)) * (size_t)rank;
    for (int j = 0; j < 16; j += 4) {
        float4 gv = (r_ok && c0 + j + 3 < rank) ? *(device const float4 *)(gw + c0 + j) : float4(0.0f);
        float4 fv = (r_ok && c0 + j + 3 < rank) ? *(device const float4 *)(fw + c0 + j) : float4(0.0f);
        if (r_ok && c0 + j + 3 >= rank) {
            for (int q = 0; q < 4; q++) {
                if (c0 + j + q < rank) {
                    gv[q] = gw[c0 + j + q];
                    fv[q] = fw[c0 + j + q];
                }
            }
        }
        *(threadgroup half4 *)&gwtile[r_loc][c0 + j] = half4(gv);
        *(threadgroup half4 *)&fwtile[r_loc][c0 + j] = half4(fv);
    }

    int bi_loc = tid >> 2;
    bool t_ok = bi_loc < nt;
    device const float *gt = gate + (size_t)(t0 + (t_ok ? bi_loc : 0)) * (size_t)rank;
    for (int j = 0; j < 16; j += 4) {
        float4 xv = (t_ok && c0 + j + 3 < rank) ? *(device const float4 *)(gt + c0 + j) : float4(0.0f);
        if (t_ok && c0 + j + 3 >= rank) {
            for (int q = 0; q < 4; q++) {
                if (c0 + j + q < rank) xv[q] = gt[c0 + j + q];
            }
        }
        gttile[c0 + j + 0][bi_loc] = half(xv.x);
        gttile[c0 + j + 1][bi_loc] = half(xv.y);
        gttile[c0 + j + 2][bi_loc] = half(xv.z);
        gttile[c0 + j + 3][bi_loc] = half(xv.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 gacc[4], facc[4];
    for (int panel = 0; panel < 4; panel++) {
        gacc[panel] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        facc[panel] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (int k0 = 0; k0 < rank; k0 += 8) {
        simdgroup_half8x8 mg, mf;
        simdgroup_load(mg, &gwtile[sg_id * 8][k0], 64, 0, false);
        simdgroup_load(mf, &fwtile[sg_id * 8][k0], 64, 0, false);
        for (int panel = 0; panel < 4; panel++) {
            if (panel >= npanels) break;
            simdgroup_half8x8 mx;
            simdgroup_load(mx, &gttile[k0][panel * 8], 32, 0, false);
            simdgroup_multiply_accumulate(gacc[panel], mg, mx, gacc[panel]);
            simdgroup_multiply_accumulate(facc[panel], mf, mx, facc[panel]);
        }
    }
    for (int panel = 0; panel < 4; panel++) {
        if (panel < npanels) {
            simdgroup_store(gacc[panel], csg[sg_id][panel], 8, 0, false);
            simdgroup_store(facc[panel], csf[sg_id][panel], 8, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int rl = (int)lane & 7;
    int panel = (int)lane >> 3;
    int o = r0 + (int)sg_id * 8 + rl;
    if (o < dim && panel < npanels) {
        int b0 = panel * 8;
        int b1 = min(b0 + 8, nt);
        for (int bi = b0; bi < b1; bi++) {
            int off = rl * 8 + (bi - b0);
            float gv = csg[sg_id][panel][off];
            float fv = csf[sg_id][panel][off];
            size_t idx = (size_t)(t0 + bi) * (size_t)dim + (size_t)o;
            out[idx] = (1.0f - tanh(fv)) * cur[idx] + tanh(gv) * msg[idx];
        }
    }
}

struct F32GemmParams {
    int rows;
    int cols;
    int nb;
};

kernel void gpu_f32_gemm_batch(
    device const float *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant F32GemmParams &p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)tg_pos.x * 8;
    int t0 = (int)tg_pos.y * 16;
    if (r0 >= p.rows || t0 >= p.nb) return;
    int nt = p.nb - t0;
    if (nt > 16) nt = 16;
    int cols = p.cols;
    int tid = (int)(sg_id * 32 + lane);

    threadgroup float wtile[8][32];
    threadgroup float xtile[16][32];

    int w_r = tid >> 4;        // 0..7
    int w_c = (tid & 15) * 2;  // 0..30
    int x_t = tid >> 3;        // 0..15
    int x_c = (tid & 7) * 4;   // 0..28
    bool w_ok = (r0 + w_r) < p.rows;
    bool x_ok = x_t < nt;
    device const float *wrow = w + (size_t)(w_ok ? (r0 + w_r) : (p.rows - 1)) * (size_t)cols;
    device const float *xtok = x + (size_t)(t0 + (x_ok ? x_t : 0)) * (size_t)cols;

    int my_r = (int)(sg_id * 2 + (lane >> 4));
    int my_t = (int)(lane & 15);
    float acc = 0.0f;

    for (int k0 = 0; k0 < cols; k0 += 32) {
        if (w_ok && k0 + w_c + 1 < cols) {
            float2 wv = *(device const float2 *)(wrow + k0 + w_c);
            wtile[w_r][w_c] = wv.x;
            wtile[w_r][w_c + 1] = wv.y;
        } else {
            wtile[w_r][w_c] = (w_ok && k0 + w_c < cols) ? wrow[k0 + w_c] : 0.0f;
            wtile[w_r][w_c + 1] = 0.0f;
        }
        if (x_ok && k0 + x_c + 3 < cols) {
            float4 xv = *(device const float4 *)(xtok + k0 + x_c);
            xtile[x_t][x_c] = xv.x;
            xtile[x_t][x_c + 1] = xv.y;
            xtile[x_t][x_c + 2] = xv.z;
            xtile[x_t][x_c + 3] = xv.w;
        } else {
            for (int j = 0; j < 4; j++) {
                xtile[x_t][x_c + j] = (x_ok && k0 + x_c + j < cols) ? xtok[k0 + x_c + j] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 32; k++) {
            acc = fma(wtile[my_r][k], xtile[my_t][k], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + my_r < p.rows && my_t < nt) {
        out[(size_t)(t0 + my_t) * (size_t)p.rows + (size_t)(r0 + my_r)] = acc;
    }
}

struct SConvParams {
    int ch;
    int K;
    int n_heads;
    int static_tap_major;
    int has_dyn;
    int has_res;
    float scale;
};

kernel void gpu_sconv_step(
    device const float *cur [[buffer(0)]],
    device const float *staticW [[buffer(1)]],
    device const float *dynTaps [[buffer(2)]],
    device float *hist [[buffer(3)]],
    device float *out [[buffer(4)]],
    device const float *res [[buffer(5)]],
    constant SConvParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = (int)gid;
    int ch = p.ch;
    if (c >= ch) return;
    int K = p.K;
    float cv = cur[c];
    float acc = 0.0f;
    if (p.static_tap_major) {
        acc = cv * staticW[c];
        for (int lag = 1; lag < K; lag++) {
            acc = fma(hist[(size_t)(K - 1 - lag) * ch + c], staticW[(size_t)lag * ch + c], acc);
        }
    } else {
        for (int tap = 0; tap < K - 1; tap++) {
            acc = fma(hist[(size_t)tap * ch + c], staticW[(size_t)c * K + tap], acc);
        }
        acc = fma(cv, staticW[(size_t)c * K + (K - 1)], acc);
    }
    if (p.has_dyn) {
        int head_dim = ch / p.n_heads;
        int h = c / head_dim;
        acc = fma(cv, dynTaps[h * K], acc);
        for (int lag = 1; lag < K; lag++) {
            acc = fma(hist[(size_t)(K - 1 - lag) * ch + c], dynTaps[h * K + lag], acc);
        }
    }
    float y = (cv + acc) * p.scale;
    out[c] = p.has_res ? (res[c] + y) : y;
    for (int i = 0; i < K - 2; i++) {
        hist[(size_t)i * ch + c] = hist[(size_t)(i + 1) * ch + c];
    }
    hist[(size_t)(K - 2) * ch + c] = cv;
}

struct SConvBatchParams {
    int ch;
    int K;
    int n_heads;
    int static_tap_major;
    int has_dyn;
    int nb;
    int in_stride;
    int dyn_stride;
    int has_res;
    int res_stride;
    float scale;
};

// All tokens of one short-conv, one dispatch. Each channel keeps its own history.
kernel void gpu_sconv_batch(
    device const float *cur_base [[buffer(0)]],
    device const float *staticW [[buffer(1)]],
    device const float *dyn_base [[buffer(2)]],
    device float *hist [[buffer(3)]],
    device float *out_base [[buffer(4)]],
    device const float *res_base [[buffer(5)]],
    constant SConvBatchParams &p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = (int)gid;
    int ch = p.ch;
    int K = p.K;
    if (c >= ch || K < 1 || K > 8) return;
    float h[7];
    for (int i = 0; i < K - 1; i++) h[i] = hist[(size_t)i * ch + c];
    for (int t = 0; t < p.nb; t++) {
        float cv = cur_base[(size_t)t * p.in_stride + c];
        if (p.nb <= 8) {
            hist[(size_t)(K - 1 + t) * ch + c] = cv;
        }
        float acc = 0.0f;
        if (p.static_tap_major) {
            acc = cv * staticW[c];
            for (int lag = 1; lag < K; lag++) {
                acc = fma(h[K - 1 - lag], staticW[(size_t)lag * ch + c], acc);
            }
        } else {
            for (int tap = 0; tap < K - 1; tap++) {
                acc = fma(h[tap], staticW[(size_t)c * K + tap], acc);
            }
            acc = fma(cv, staticW[(size_t)c * K + (K - 1)], acc);
        }
        if (p.has_dyn) {
            int head_dim = ch / p.n_heads;
            int hd = c / head_dim;
            device const float *dyn = dyn_base + (size_t)t * p.dyn_stride;
            acc = fma(cv, dyn[hd * K], acc);
            for (int lag = 1; lag < K; lag++) {
                acc = fma(h[K - 1 - lag], dyn[hd * K + lag], acc);
            }
        }
        float y = (cv + acc) * p.scale;
        if (p.has_res) y += res_base[(size_t)t * p.res_stride + c];
        out_base[(size_t)t * ch + c] = y;
        for (int i = 0; i < K - 2; i++) h[i] = h[i + 1];
        if (K >= 2) h[K - 2] = cv;
    }
    for (int i = 0; i < K - 1; i++) hist[(size_t)i * ch + c] = h[i];
}

struct L2ClipParams {
    int head_dim;
    int has_scale;
    float threshold;
    float mul_tau;
};

kernel void gpu_l2_clip(
    device float *x [[buffer(0)]],
    device const float *scale [[buffer(1)]],
    constant L2ClipParams &p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[4];
    int hd = p.head_dim;
    device float *xh = x + (size_t)tg_id * hd;
    float ss = 0.0f;
    if (p.has_scale) {
        device const float *sh = scale + (size_t)tg_id * hd;
        for (int d = (int)tid; d < hd; d += 128) {
            float v = xh[d] * sh[d];
            xh[d] = v;
            ss = fma(v, v, ss);
        }
    } else {
        for (int d = (int)tid; d < hd; d += 128) {
            float v = xh[d];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) tg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 4) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) {
            float norm = sqrt(tot);
            float fac = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;
            tg_sum[0] = fac * p.mul_tau;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = tg_sum[0];
    if (fac != 1.0f) {
        for (int d = (int)tid; d < hd; d += 128) {
            xh[d] *= fac;
        }
    }
}

struct L2BatchParams {
    int head_dim;
    int has_scale;
    int use_tau;
    int stride;
    int n_heads;
    float threshold;
};

// Grid (n_heads, n_tok). Optional per-token multiplier in taus (null = 1).
kernel void gpu_l2_clip_batch(
    device float *x [[buffer(0)]],
    device const float *scale [[buffer(1)]],
    device const float *taus [[buffer(2)]],
    constant L2BatchParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[4];
    int hd = p.head_dim;
    int head = (int)tg.x;
    int tok = (int)tg.y;
    if (head >= p.n_heads) return;
    device float *xh = x + (size_t)tok * p.stride + (size_t)head * hd;
    float ss = 0.0f;
    if (p.has_scale) {
        device const float *sh = scale + (size_t)head * hd;
        for (int d = (int)tid; d < hd; d += 128) {
            float v = xh[d] * sh[d];
            xh[d] = v;
            ss = fma(v, v, ss);
        }
    } else {
        for (int d = (int)tid; d < hd; d += 128) {
            float v = xh[d];
            ss = fma(v, v, ss);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0) tg_sum[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = (lane < 4) ? tg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) {
            float norm = sqrt(tot);
            float fac = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;
            float mul = p.use_tau ? taus[tok] : 1.0f;
            tg_sum[0] = fac * mul;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fac = tg_sum[0];
    if (fac != 1.0f) {
        for (int d = (int)tid; d < hd; d += 128) {
            xh[d] *= fac;
        }
    }
}

struct KVStoreBF16Params {
    int kv_dim;
    int slot_off;
};

kernel void gpu_kv_store_bf16(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device ushort *k_cache [[buffer(2)]],
    device ushort *v_cache [[buffer(3)]],
    constant KVStoreBF16Params &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int i = (int)gid;
    if (i >= p.kv_dim) return;
    uint bk = as_type<uint>(k[i]);
    k_cache[p.slot_off + i] = ushort((bk + 0x7fffu + ((bk >> 16) & 1u)) >> 16);
    uint bv = as_type<uint>(v[i]);
    v_cache[p.slot_off + i] = ushort((bv + 0x7fffu + ((bv >> 16) & 1u)) >> 16);
}

struct KVStoreQ4Params {
    int kv_dim;
    int byte_off;
};

kernel void gpu_kv_store_q4(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device uchar *kq4 [[buffer(2)]],
    device uchar *vq4 [[buffer(3)]],
    constant KVStoreQ4Params &p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int b = (int)tg_pos.x;
    bool is_v = (tg_pos.y == 1);
    device const float *src = (is_v ? v : k) + b * 32;
    device uchar *dst = (is_v ? vq4 : kq4) + p.byte_off + b * 18;
    float val = src[lane];
    float amax = simd_max(fabs(val));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = clamp(int(round(val * id)) + 8, 0, 15);
    int q_hi = simd_shuffle_down(q, 16);
    if (lane == 0) {
        ushort hd = as_type<ushort>(half(d));
        dst[0] = uchar(hd & 0xffu);
        dst[1] = uchar(hd >> 8);
    }
    if (lane < 16) {
        dst[2 + lane] = uchar((q & 15) | ((q_hi & 15) << 4));
    }
}

struct KVBF16BatchParams {
    int kv_dim;
    int pos0;
    int is_swa;
    int window;
    int nb;
};

kernel void gpu_kv_store_bf16_batch(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device ushort *k_cache [[buffer(2)]],
    device ushort *v_cache [[buffer(3)]],
    constant KVBF16BatchParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int i = (int)gid.x;
    int t = (int)gid.y;
    if (i >= p.kv_dim || t >= p.nb) return;
    int pos = p.pos0 + t;
    int slot = p.is_swa ? (pos % p.window) : pos;
    size_t dst = (size_t)slot * p.kv_dim + i;
    size_t src = (size_t)t * p.kv_dim + i;
    uint bk = as_type<uint>(k[src]);
    k_cache[dst] = ushort((bk + 0x7fffu + ((bk >> 16) & 1u)) >> 16);
    uint bv = as_type<uint>(v[src]);
    v_cache[dst] = ushort((bv + 0x7fffu + ((bv >> 16) & 1u)) >> 16);
}

struct KVQ4BatchParams {
    int kv_dim;
    int q4_bytes;
    int pos0;
    int nb;
};

kernel void gpu_kv_store_q4_batch(
    device const float *k [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device uchar *kq4 [[buffer(2)]],
    device uchar *vq4 [[buffer(3)]],
    constant KVQ4BatchParams &p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int b = (int)tg_pos.x;
    int is_v = (int)tg_pos.y;
    int tok = (int)tg_pos.z;
    int nblk = p.kv_dim >> 5;
    if (b >= nblk || tok >= p.nb || is_v > 1) return;
    device const float *base = is_v ? v : k;
    device const float *src = base + (size_t)tok * p.kv_dim + b * 32;
    device uchar *dst = (is_v ? vq4 : kq4) + (size_t)(p.pos0 + tok) * p.q4_bytes + b * 18;
    float val = src[lane];
    float amax = simd_max(fabs(val));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = clamp(int(round(val * id)) + 8, 0, 15);
    int q_hi = simd_shuffle_down(q, 16);
    if (lane == 0) {
        ushort hd = as_type<ushort>(half(d));
        dst[0] = uchar(hd & 0xffu);
        dst[1] = uchar(hd >> 8);
    }
    if (lane < 16) {
        dst[2 + lane] = uchar((q & 15) | ((q_hi & 15) << 4));
    }
}

struct MLPResBatchParams {
    int n_blocks;
    int dim;
    float eps;
    float scale;
    int block_stride;
};

// One threadgroup per token. Blocks are [tok, block_stride, dim], cur is [tok, dim], one shared query.
kernel void gpu_mlp_res_batch(
    device const float *blocks [[buffer(0)]],
    device const float *cur [[buffer(1)]],
    device const float *query [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MLPResBatchParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    threadgroup float invs[17];
    threadgroup float weights[17];
    int dim = p.dim;
    int n_blocks = p.n_blocks;
    int n_states = n_blocks + 1;
    if (n_states > 17 || dim <= 0) return;
    device const float *cur_t = cur + (size_t)tg_id * dim;
    device const float *blk_t = blocks + (size_t)tg_id * p.block_stride * dim;
    for (int s = 0; s < n_states; s++) {
        device const float *st = (s < n_blocks) ? (blk_t + (size_t)s * dim) : cur_t;
        float ss = 0.0f;
        for (int i = (int)tid; i < dim; i += 256) {
            float v = st[i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0) tg_sum[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0) invs[s] = rsqrt(tot / float(dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int s = 0; s < n_states; s++) {
        device const float *st = (s < n_blocks) ? (blk_t + (size_t)s * dim) : cur_t;
        float inv = invs[s];
        float dot = 0.0f;
        for (int i = (int)tid; i < dim; i += 256) {
            dot = fma(st[i] * inv, query[i], dot);
        }
        dot = simd_sum(dot);
        if (lane == 0) tg_sum[sg_id] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0) weights[s] = tot * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; s++) {
            if (weights[s] > mx) mx = weights[s];
        }
        float den = 0.0f;
        for (int s = 0; s < n_states; s++) {
            weights[s] = exp(weights[s] - mx);
            den += weights[s];
        }
        float inv_den = 1.0f / den;
        for (int s = 0; s < n_states; s++) weights[s] *= inv_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *ov = out + (size_t)tg_id * dim;
    for (int d = (int)tid; d < dim; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < n_states; s++) {
            device const float *st = (s < n_blocks) ? (blk_t + (size_t)s * dim) : cur_t;
            acc = fma(weights[s] * invs[s], st[d], acc);
        }
        ov[d] = acc;
    }
}

struct BankMsgParams {
    int n_states;
    int dim;
    float eps;
    float scale;
    int bank_stride;
};

// One threadgroup per token. RMS + softmax mix of bank states against one query.
kernel void gpu_bank_msg_batch(
    device const float *bank [[buffer(0)]],
    device const float *query [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant BankMsgParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_sum[8];
    threadgroup float invs[16];
    threadgroup float weights[16];
    int dim = p.dim;
    int n_states = p.n_states;
    if (n_states <= 0 || n_states > 16 || dim <= 0) return;
    device const float *bk = bank + (size_t)tg_id * (size_t)p.bank_stride * (size_t)dim;
    for (int s = 0; s < n_states; s++) {
        device const float *st = bk + (size_t)s * dim;
        float ss = 0.0f;
        for (int i = (int)tid; i < dim; i += 256) {
            float v = st[i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0) tg_sum[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0) invs[s] = rsqrt(tot / float(dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int s = 0; s < n_states; s++) {
        device const float *st = bk + (size_t)s * dim;
        float inv = invs[s];
        float dot = 0.0f;
        for (int i = (int)tid; i < dim; i += 256) {
            dot = fma(st[i] * inv, query[i], dot);
        }
        dot = simd_sum(dot);
        if (lane == 0) tg_sum[sg_id] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            float tot = (lane < 8) ? tg_sum[lane] : 0.0f;
            tot = simd_sum(tot);
            if (lane == 0) weights[s] = tot * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; s++) {
            if (weights[s] > mx) mx = weights[s];
        }
        float den = 0.0f;
        for (int s = 0; s < n_states; s++) {
            weights[s] = exp(weights[s] - mx);
            den += weights[s];
        }
        float inv_den = 1.0f / den;
        for (int s = 0; s < n_states; s++) weights[s] *= inv_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *ov = out + (size_t)tg_id * dim;
    for (int d = (int)tid; d < dim; d += 256) {
        float acc = 0.0f;
        device const float *base = bk + d;
        for (int s = 0; s < n_states; s++) {
            acc = fma(weights[s] * invs[s], base[(size_t)s * dim], acc);
        }
        ov[d] = acc;
    }
}

struct PackParams {
    int nb;
    int len;
    int src_stride;
    int src_off;
    int dst_stride;
};

kernel void gpu_pack_rows(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant PackParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int i = (int)gid.x;
    int t = (int)gid.y;
    if (t >= p.nb || i >= p.len) return;
    dst[(size_t)t * p.dst_stride + i] = src[(size_t)t * p.src_stride + p.src_off + i];
}

struct Q4AttnParams {
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int rel_limit;
    int pos;
    int start_pos;
    float inv_sqrt_d;
};

kernel void gpu_q4_attn_gated(
    device const float *q [[buffer(0)]],
    device const float *r [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device const float *rel_proj [[buffer(4)]],
    device const uchar *k_cache [[buffer(5)]],
    device const uchar *v_cache [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant Q4AttnParams &p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int h = (int)tg_id;
    int kv_group = p.heads / p.kv_heads;
    int kvh = h / kv_group;
    int n_ctx = p.pos - p.start_pos + 1;
    int nb = p.head_dim >> 5;
    int head_bytes = nb * 18;
    int kv_stride = p.kv_heads * head_bytes;

    float4 qh = *(device const float4 *)(q + h * p.head_dim + lane * 4);
    float sink = sinks[h];
    device const float *rh = r + h * p.d_rel;

    int blk = (int)lane >> 3;      // 0..3 (for head_dim=128)
    int sub = (int)lane & 7;       // 0..7
    bool hi_nib = (sub >= 4);
    int byte_in_blk = (sub & 3) * 4;

    float m_i = (sg_id == 0) ? 0.0f : -1e30f;
    float d_i = (sg_id == 0) ? 1.0f : 0.0f;
    float4 acc_v = float4(0.0f);

    for (int idx = (int)sg_id; idx < n_ctx; idx += 4) {
        int kp_pos = p.start_pos + idx;
        size_t base_off = (size_t)kp_pos * kv_stride + (size_t)kvh * head_bytes + (size_t)blk * 18;
        device const uchar *kb = k_cache + base_off;
        ushort khd_u = ushort(kb[0]) | (ushort(kb[1]) << 8);
        float khd = float(as_type<half>(khd_u));
        uchar4 kq = *(device const uchar4 *)(kb + 2 + byte_in_blk);
        float4 kv;
        if (!hi_nib) {
            kv = float4(float(int(kq.x & 15) - 8), float(int(kq.y & 15) - 8),
                        float(int(kq.z & 15) - 8), float(int(kq.w & 15) - 8)) * khd;
        } else {
            kv = float4(float(int(kq.x >> 4) - 8), float(int(kq.y >> 4) - 8),
                        float(int(kq.z >> 4) - 8), float(int(kq.w >> 4) - 8)) * khd;
        }
        float dot_v = simd_sum(dot(qh, kv));
        float rel_bias = 0.0f;
        int dist = p.pos - kp_pos;
        if (dist < p.rel_limit) {
            device const float *rp = rel_proj + dist * p.d_rel;
            float rb = 0.0f;
            if ((int)lane < p.d_rel) rb = rh[lane] * rp[lane];
            rel_bias = simd_sum(rb);
        }
        float sc = dot_v * p.inv_sqrt_d + rel_bias - sink;
        float m_new = max(m_i, sc);
        float alpha = exp(m_i - m_new);
        float w = exp(sc - m_new);
        d_i = d_i * alpha + w;
        m_i = m_new;

        device const uchar *vb = v_cache + base_off;
        ushort vhd_u = ushort(vb[0]) | (ushort(vb[1]) << 8);
        float vhd = float(as_type<half>(vhd_u));
        uchar4 vq = *(device const uchar4 *)(vb + 2 + byte_in_blk);
        float4 vv;
        if (!hi_nib) {
            vv = float4(float(int(vq.x & 15) - 8), float(int(vq.y & 15) - 8),
                        float(int(vq.z & 15) - 8), float(int(vq.w & 15) - 8)) * vhd;
        } else {
            vv = float4(float(int(vq.x >> 4) - 8), float(int(vq.y >> 4) - 8),
                        float(int(vq.z >> 4) - 8), float(int(vq.w >> 4) - 8)) * vhd;
        }
        acc_v = fma(acc_v, float4(alpha), vv * w);
    }

    threadgroup float tg_m[4];
    threadgroup float tg_d[4];
    threadgroup float tg_v[4 * 128];
    if (lane == 0) {
        tg_m[sg_id] = m_i;
        tg_d[sg_id] = d_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float corr = exp(m_i - gm);
    acc_v *= corr;
    if (lane == 0) tg_d[sg_id] = d_i * corr;
    *(threadgroup float4 *)(tg_v + sg_id * 128 + lane * 4) = acc_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float den = tg_d[0] + tg_d[1] + tg_d[2] + tg_d[3];
        float4 sum_v = *(threadgroup float4 *)(tg_v + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 128 + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 256 + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 384 + lane * 4);
        float4 g4 = *(device const float4 *)(gate + h * p.head_dim + lane * 4);
        float4 sig4 = 1.0f / (1.0f + exp(-g4));
        *(device float4 *)(out + h * p.head_dim + lane * 4) = (sum_v / den) * sig4;
    }
}

struct Q4AttnSplitParams {
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int rel_limit;
    int pos;
    int start_pos;
    int n_splits;
    float inv_sqrt_d;
};

kernel void gpu_q4_attn_split(
    device const float *q [[buffer(0)]],
    device const float *r [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *rel_proj [[buffer(3)]],
    device const uchar *k_cache [[buffer(4)]],
    device const uchar *v_cache [[buffer(5)]],
    device float *partial [[buffer(6)]], // [heads * n_splits * (2 + head_dim)]
    constant Q4AttnSplitParams &p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int h = (int)tg_id.x;
    int sp = (int)tg_id.y;
    int kv_group = p.heads / p.kv_heads;
    int kvh = h / kv_group;
    int n_ctx = p.pos - p.start_pos + 1;
    int chunk = (n_ctx + p.n_splits - 1) / p.n_splits;
    int sp_start = sp * chunk;
    int sp_end = min(sp_start + chunk, n_ctx);

    int nb = p.head_dim >> 5;
    int head_bytes = nb * 18;
    int kv_stride = p.kv_heads * head_bytes;

    float4 qh = *(device const float4 *)(q + h * p.head_dim + lane * 4);
    float sink = sinks[h];
    device const float *rh = r + h * p.d_rel;

    int blk = (int)lane >> 3;
    int sub = (int)lane & 7;
    bool hi_nib = (sub >= 4);
    int byte_in_blk = (sub & 3) * 4;

    float m_i = (sp == 0 && sg_id == 0) ? 0.0f : -1e30f;
    float d_i = (sp == 0 && sg_id == 0) ? 1.0f : 0.0f;
    float4 acc_v = float4(0.0f);

    for (int idx = sp_start + (int)sg_id; idx < sp_end; idx += 4) {
        int kp_pos = p.start_pos + idx;
        size_t base_off = (size_t)kp_pos * kv_stride + (size_t)kvh * head_bytes + (size_t)blk * 18;
        device const uchar *kb = k_cache + base_off;
        ushort khd_u = ushort(kb[0]) | (ushort(kb[1]) << 8);
        float khd = float(as_type<half>(khd_u));
        uchar4 kq = *(device const uchar4 *)(kb + 2 + byte_in_blk);
        float4 kv;
        if (!hi_nib) {
            kv = float4(float(int(kq.x & 15) - 8), float(int(kq.y & 15) - 8),
                        float(int(kq.z & 15) - 8), float(int(kq.w & 15) - 8)) * khd;
        } else {
            kv = float4(float(int(kq.x >> 4) - 8), float(int(kq.y >> 4) - 8),
                        float(int(kq.z >> 4) - 8), float(int(kq.w >> 4) - 8)) * khd;
        }
        float dot_v = simd_sum(dot(qh, kv));
        float rel_bias = 0.0f;
        int dist = p.pos - kp_pos;
        if (dist < p.rel_limit) {
            device const float *rp = rel_proj + dist * p.d_rel;
            float rb = 0.0f;
            if ((int)lane < p.d_rel) rb = rh[lane] * rp[lane];
            rel_bias = simd_sum(rb);
        }
        float sc = dot_v * p.inv_sqrt_d + rel_bias - sink;
        float m_new = max(m_i, sc);
        float alpha = exp(m_i - m_new);
        float w = exp(sc - m_new);
        d_i = d_i * alpha + w;
        m_i = m_new;

        device const uchar *vb = v_cache + base_off;
        ushort vhd_u = ushort(vb[0]) | (ushort(vb[1]) << 8);
        float vhd = float(as_type<half>(vhd_u));
        uchar4 vq = *(device const uchar4 *)(vb + 2 + byte_in_blk);
        float4 vv;
        if (!hi_nib) {
            vv = float4(float(int(vq.x & 15) - 8), float(int(vq.y & 15) - 8),
                        float(int(vq.z & 15) - 8), float(int(vq.w & 15) - 8)) * vhd;
        } else {
            vv = float4(float(int(vq.x >> 4) - 8), float(int(vq.y >> 4) - 8),
                        float(int(vq.z >> 4) - 8), float(int(vq.w >> 4) - 8)) * vhd;
        }
        acc_v = fma(acc_v, float4(alpha), vv * w);
    }

    threadgroup float tg_m[4];
    threadgroup float tg_d[4];
    threadgroup float tg_v[4 * 128];
    if (lane == 0) {
        tg_m[sg_id] = m_i;
        tg_d[sg_id] = d_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float corr = exp(m_i - gm);
    acc_v *= corr;
    if (lane == 0) tg_d[sg_id] = d_i * corr;
    *(threadgroup float4 *)(tg_v + sg_id * 128 + lane * 4) = acc_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        int stride = 2 + p.head_dim;
        device float *dst = partial + (size_t)(h * p.n_splits + sp) * stride;
        if (lane == 0) {
            dst[0] = gm;
            dst[1] = tg_d[0] + tg_d[1] + tg_d[2] + tg_d[3];
        }
        float4 sum_v = *(threadgroup float4 *)(tg_v + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 128 + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 256 + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 384 + lane * 4);
        *(device float4 *)(dst + 2 + lane * 4) = sum_v;
    }
}

kernel void gpu_q4_attn_reduce(
    device const float *partial [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Q4AttnSplitParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int h = (int)tg_id;
    int stride = 2 + p.head_dim;
    device const float *base = partial + (size_t)(h * p.n_splits) * stride;
    float gm = -1e30f;
    for (int sp = 0; sp < p.n_splits; sp++) {
        gm = max(gm, base[sp * stride]);
    }
    float den = 0.0f;
    float4 sum_v = float4(0.0f);
    for (int sp = 0; sp < p.n_splits; sp++) {
        device const float *src = base + sp * stride;
        float w = exp(src[0] - gm);
        den += src[1] * w;
        sum_v = fma(*(device const float4 *)(src + 2 + lane * 4), float4(w), sum_v);
    }
    float4 g4 = *(device const float4 *)(gate + h * p.head_dim + lane * 4);
    float4 sig4 = 1.0f / (1.0f + exp(-g4));
    *(device float4 *)(out + h * p.head_dim + lane * 4) = (sum_v / den) * sig4;
}

kernel void gpu_add_vec(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant int &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid < n) out[gid] = a[gid] + b[gid];
}

kernel void gpu_copy_vec(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant int &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid < n) dst[gid] = src[gid];
}

struct RouteParams {
    int n;
    int k;
    int has_bias;
    float scale;
};

kernel void gpu_route_topk(
    device const float *logits [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device int *ids_out [[buffer(2)]],
    device float *weights_out [[buffer(3)]],
    constant RouteParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float scores[8];
    float sel[8];
    bool used[8];
    int n = p.n;
    int m = 0;
    for (int i = (int)lane; i < n; i += 32, m++) {
        float s = 1.0f / (1.0f + exp(-logits[i]));
        scores[m] = s;
        sel[m] = p.has_bias ? (s + bias[i]) : s;
        used[m] = false;
    }
    float sum = 0.0f;
    float w_buf[8];
    for (int j = 0; j < p.k; j++) {
        float localVal = -1e30f;
        int localIdx = 0x7fffffff;
        int localM = -1;
        for (int t = 0; t < m; t++) {
            if (!used[t] && sel[t] > localVal) {
                localVal = sel[t];
                localIdx = t * 32 + (int)lane;
                localM = t;
            }
        }
        float gmax = simd_max(localVal);
        int cand = (localVal == gmax) ? localIdx : 0x7fffffff;
        int winIdx = simd_min(cand);
        float myScore = 0.0f;
        if (localIdx == winIdx && localM >= 0) {
            used[localM] = true;
            myScore = scores[localM];
        }
        float winScore = simd_sum(myScore);
        if (lane == 0) {
            ids_out[j] = winIdx;
            w_buf[j] = winScore;
            sum += winScore;
        }
    }
    if (lane == 0) {
        float inv_den = p.scale / (sum + 1e-20f);
        for (int j = 0; j < p.k; j++) {
            weights_out[j] = w_buf[j] * inv_den;
        }
    }
}

kernel void gpu_route_topk_batch(
    device const float *logits_base [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device int *ids_base [[buffer(2)]],
    device float *weights_base [[buffer(3)]],
    constant RouteParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const float *logits = logits_base + (size_t)tg_id * p.n;
    device int *ids_out = ids_base + (size_t)tg_id * p.k;
    device float *weights_out = weights_base + (size_t)tg_id * p.k;
    float scores[8];
    float sel[8];
    bool used[8];
    int n = p.n;
    int m = 0;
    for (int i = (int)lane; i < n; i += 32, m++) {
        float s = 1.0f / (1.0f + exp(-logits[i]));
        scores[m] = s;
        sel[m] = p.has_bias ? (s + bias[i]) : s;
        used[m] = false;
    }
    float sum = 0.0f;
    float w_buf[8];
    for (int j = 0; j < p.k; j++) {
        float localVal = -1e30f;
        int localIdx = 0x7fffffff;
        int localM = -1;
        for (int t = 0; t < m; t++) {
            if (!used[t] && sel[t] > localVal) {
                localVal = sel[t];
                localIdx = t * 32 + (int)lane;
                localM = t;
            }
        }
        float gmax = simd_max(localVal);
        int cand = (localVal == gmax) ? localIdx : 0x7fffffff;
        int winIdx = simd_min(cand);
        float myScore = 0.0f;
        if (localIdx == winIdx && localM >= 0) {
            used[localM] = true;
            myScore = scores[localM];
        }
        float winScore = simd_sum(myScore);
        if (lane == 0) {
            ids_out[j] = winIdx;
            w_buf[j] = winScore;
            sum += winScore;
        }
    }
    if (lane == 0) {
        float inv_den = p.scale / (sum + 1e-20f);
        for (int j = 0; j < p.k; j++) {
            weights_out[j] = w_buf[j] * inv_den;
        }
    }
}

struct GPUExpertDesc {
    uint64_t w13_raw;
    uint64_t w13_sc;
    uint64_t w2_raw;
    uint64_t w2_sc;
    float w13_gs;
    float w2_gs;
};

struct MultiIDDescCore {
    uint64_t raw;
    uint64_t x;
    uint64_t out;
    int nb;
    int rows;
    int cols;
    int split;
    float gs;
    int pad0;
};

struct MoePrepParams {
    int n_tok;
    int k_act;
    int n_exp;
    int hidden;
    int inter;
    uint64_t scratch_addr;
    uint64_t x_off;
    uint64_t w13_off;
    uint64_t act_off;
    uint64_t w2_off;
    int rtile13;
    int rtile2;
};

kernel void gpu_moe_prep_mm32(
    device const int *ids [[buffer(0)]],
    device const GPUExpertDesc *table [[buffer(1)]],
    device MultiIDDescCore *d13 [[buffer(2)]],
    device MultiIDDescCore *d2 [[buffer(3)]],
    device uint *ind [[buffer(4)]],
    device int *exp_tok [[buffer(5)]],
    device int *exp_j [[buffer(6)]],
    device int *tile_tok [[buffer(7)]],
    device int *slot_out [[buffer(8)]],
    constant MoePrepParams &p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_int cnt[128];
    threadgroup int off_tok[128];
    threadgroup int off_tile[128];
    if (tid < 128) {
        atomic_store_explicit(&cnt[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = (int)tid; t < p.n_tok; t += 256) {
        for (int j = 0; j < p.k_act; j++) {
            int eid = ids[t * p.k_act + j];
            if (eid >= 0 && eid < p.n_exp) {
                int pos = atomic_fetch_add_explicit(&cnt[eid], 1, memory_order_relaxed);
                if (pos < 1024) {
                    exp_tok[eid * 1024 + pos] = t;
                    exp_j[eid * 1024 + pos] = j;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int tot_tok = 0;
        int tot_tile = 0;
        for (int e = 0; e < p.n_exp; e++) {
            int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            if (c > 1024) c = 1024;
            off_tok[e] = tot_tok;
            off_tile[e] = tot_tile;
            tot_tok += c;
            tot_tile += (c + 31) >> 5;
        }
        ind[0] = (uint)((2 * p.inter + p.rtile13 - 1) / p.rtile13);
        ind[1] = (uint)tot_tile;
        ind[2] = 1;
        ind[3] = (uint)((tot_tok * p.inter + 127) / 128);
        ind[4] = 1;
        ind[5] = 1;
        ind[6] = (uint)((p.hidden + p.rtile2 - 1) / p.rtile2);
        ind[7] = (uint)tot_tile;
        ind[8] = 1;
        ind[9] = (uint)(tot_tok * p.inter);
        ind[10] = (uint)tot_tok;
        ind[11] = 1;
        ind[12] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int e = (int)tid; e < p.n_exp; e += 256) {
        int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        if (c > 1024) c = 1024;
        if (c <= 0) continue;
        int t0 = off_tok[e];
        int tile0 = off_tile[e];
        GPUExpertDesc ed = table[e];
        int nt = (c + 31) >> 5;
        for (int ti = 0; ti < nt; ti++) {
            int bi0 = ti << 5;
            int nb = c - bi0;
            if (nb > 32) nb = 32;
            int s0 = t0 + bi0;
            int idx = tile0 + ti;
            d13[idx].raw = ed.w13_raw;
            d13[idx].x = p.scratch_addr + p.x_off + (uint64_t)s0 * (uint64_t)p.hidden * 4ULL;
            d13[idx].out = p.scratch_addr + p.w13_off + (uint64_t)s0 * (uint64_t)(2 * p.inter) * 4ULL;
            d13[idx].nb = nb;
            d13[idx].rows = 2 * p.inter;
            d13[idx].cols = p.hidden;
            d13[idx].split = 1;
            d13[idx].gs = ed.w13_gs;
            d13[idx].pad0 = 0;

            d2[idx].raw = ed.w2_raw;
            d2[idx].x = p.scratch_addr + p.act_off + (uint64_t)s0 * (uint64_t)p.inter * 4ULL;
            d2[idx].out = p.scratch_addr + p.w2_off + (uint64_t)s0 * (uint64_t)p.hidden * 4ULL;
            d2[idx].nb = nb;
            d2[idx].rows = p.hidden;
            d2[idx].cols = p.inter;
            d2[idx].split = 0;
            d2[idx].gs = ed.w2_gs;
            d2[idx].pad0 = 0;
        }
        for (int pos = 0; pos < c; pos++) {
            int tok = exp_tok[e * 1024 + pos];
            int j = exp_j[e * 1024 + pos];
            int s = t0 + pos;
            tile_tok[s] = tok;
            slot_out[tok * p.k_act + j] = s;
        }
    }
}

kernel void gpu_moe_gather_x(
    device const float *norm [[buffer(0)]],
    device const int *tile_tok [[buffer(1)]],
    device float *x_out [[buffer(2)]],
    constant int &hidden [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int tok = tile_tok[tg_id];
    device const float *src = norm + (size_t)tok * (size_t)hidden;
    device float *dst = x_out + (size_t)tg_id * (size_t)hidden;
    int h4 = hidden >> 2;
    device const float4 *s4 = (device const float4 *)src;
    device float4 *d4 = (device float4 *)dst;
    for (int i = (int)tid; i < h4; i += 256) {
        d4[i] = s4[i];
    }
}

struct MoeIndParams {
    int rows;
    int cols;
    int is_w2;
};

kernel void nvfp4_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant MoeIndParams &p [[buffer(4)]],
    constant float *fp8_lut [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int ei = (int)tg_pos.y;
    int cols = p.cols;
    device const float *x = p.is_w2 ? (x_base + (size_t)ei * cols) : x_base;
    threadgroup half tg_x[2304];
    for (int j = (int)tid * 4; j < cols; j += 512) {
        *(threadgroup half4 *)(tg_x + j) = half4(*(device const float4 *)(x + j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int)(tg_pos.x * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int eid = ids[ei];
    GPUExpertDesc ed = table[eid];
    device const uchar *raw = (device const uchar *)(p.is_w2 ? ed.w2_raw : ed.w13_raw);
    device const uchar *scales = (device const uchar *)(p.is_w2 ? ed.w2_sc : ed.w13_sc);
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int stride = cols >> 1;
    int n_blocks = cols >> 4;
    device const uchar *w0 = raw + (size_t)r0 * stride;
    device const uchar *w1 = has_r1 ? (raw + (size_t)r1 * stride) : w0;
    device const uchar *sc0 = scales + (size_t)r0 * n_blocks;
    device const uchar *sc1 = has_r1 ? (scales + (size_t)r1 * n_blocks) : sc0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = (int)lane; b < n_blocks; b += 32) {
        int j = b << 4;
        half4 x0 = *(threadgroup const half4 *)(tg_x + j);
        half4 x1 = *(threadgroup const half4 *)(tg_x + j + 4);
        half4 x2 = *(threadgroup const half4 *)(tg_x + j + 8);
        half4 x3 = *(threadgroup const half4 *)(tg_x + j + 12);

        device const uchar *p0 = w0 + (b << 3);
        uchar4 b0a = *(device const uchar4 *)(p0);
        uchar4 b0b = *(device const uchar4 *)(p0 + 4);
        half4 d0 = half4(kE2M1_H[b0a.x & 15], kE2M1_H[b0a.x >> 4], kE2M1_H[b0a.y & 15], kE2M1_H[b0a.y >> 4]) * x0;
        d0 = fma(half4(kE2M1_H[b0a.z & 15], kE2M1_H[b0a.z >> 4], kE2M1_H[b0a.w & 15], kE2M1_H[b0a.w >> 4]), x1, d0);
        d0 = fma(half4(kE2M1_H[b0b.x & 15], kE2M1_H[b0b.x >> 4], kE2M1_H[b0b.y & 15], kE2M1_H[b0b.y >> 4]), x2, d0);
        d0 = fma(half4(kE2M1_H[b0b.z & 15], kE2M1_H[b0b.z >> 4], kE2M1_H[b0b.w & 15], kE2M1_H[b0b.w >> 4]), x3, d0);
        float s0 = float(d0.x + d0.y) + float(d0.z + d0.w);
        acc0 = fma(s0, fp8_lut[sc0[b]], acc0);

        if (has_r1) {
            device const uchar *p1 = w1 + (b << 3);
            uchar4 b1a = *(device const uchar4 *)(p1);
            uchar4 b1b = *(device const uchar4 *)(p1 + 4);
            half4 d1 = half4(kE2M1_H[b1a.x & 15], kE2M1_H[b1a.x >> 4], kE2M1_H[b1a.y & 15], kE2M1_H[b1a.y >> 4]) * x0;
            d1 = fma(half4(kE2M1_H[b1a.z & 15], kE2M1_H[b1a.z >> 4], kE2M1_H[b1a.w & 15], kE2M1_H[b1a.w >> 4]), x1, d1);
            d1 = fma(half4(kE2M1_H[b1b.x & 15], kE2M1_H[b1b.x >> 4], kE2M1_H[b1b.y & 15], kE2M1_H[b1b.y >> 4]), x2, d1);
            d1 = fma(half4(kE2M1_H[b1b.z & 15], kE2M1_H[b1b.z >> 4], kE2M1_H[b1b.w & 15], kE2M1_H[b1b.w >> 4]), x3, d1);
            float s1 = float(d1.x + d1.y) + float(d1.z + d1.w);
            acc1 = fma(s1, fp8_lut[sc1[b]], acc1);
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void bf16_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant MoeIndParams &p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int ei = (int)tg_pos.y;
    int cols = p.cols;
    int r0 = (int)(tg_pos.x * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int eid = ids[ei];
    GPUExpertDesc ed = table[eid];
    device const ushort *raw = (device const ushort *)(p.is_w2 ? ed.w2_raw : ed.w13_raw);
    device const float *x = p.is_w2 ? (x_base + (size_t)ei * cols) : x_base;
    device float *out = out_base + (size_t)ei * p.rows;
    device const ushort *w0 = raw + (size_t)r0 * cols;
    device const ushort *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = (int)lane; j < cols; j += 32) {
        float xv = x[j];
        acc0 = fma(as_type<float>(uint(w0[j]) << 16), xv, acc0);
        if (has_r1) acc1 = fma(as_type<float>(uint(w1[j]) << 16), xv, acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}
)MSL";

static inline size_t align256c(size_t n) { return (n + 255) & ~(size_t)255; }

static id<MTLComputePipelineState> make_core_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (err) {
        NSLog(@"Core Metal pipeline %@ error: %@", name, err);
        return nil;
    }
    return pso;
}

int metal_core_init(void) {
    if (g_core_ready) return 1;
    id<MTLDevice> dev = metal_get_device();
    if (!dev) return 0;
    @autoreleasepool {
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        NSString *fullSrc = g_core_ggml_src ? [kCoreMetalSource stringByAppendingString:g_core_ggml_src] : kCoreMetalSource;
        id<MTLLibrary> lib = [dev newLibraryWithSource:fullSrc options:opts error:&err];
        if (!lib) {
            NSLog(@"Core Metal shader compile error: %@", err);
            return 0;
        }
        g_cp_rms = make_core_pso(dev, lib, @"gpu_rms_norm");
        g_cp_rms_cur = make_core_pso(dev, lib, @"gpu_rms_norm_with_cur");
        g_cp_rms3 = make_core_pso(dev, lib, @"gpu_rms_norm3");
        g_cp_attn_res = make_core_pso(dev, lib, @"gpu_attn_res_mix");
        g_cp_loop_comb = make_core_pso(dev, lib, @"gpu_loop_ctrl_combine");
        g_cp_loop_up = make_core_pso(dev, lib, @"gpu_loop_ctrl_up_combine");
        g_cp_loop_up_batch = make_core_pso(dev, lib, @"gpu_loop_ctrl_up_batch");
        g_cp_loop_f32 = make_core_pso(dev, lib, @"gpu_loop_ctrl_f32_batch");
        g_cp_loop_f32_down = make_core_pso(dev, lib, @"gpu_loop_ctrl_f32_down");
        g_cp_loop_f32_up = make_core_pso(dev, lib, @"gpu_loop_ctrl_f32_up");
        g_cp_f32_gemm = make_core_pso(dev, lib, @"gpu_f32_gemm_batch");
        g_cp_sconv = make_core_pso(dev, lib, @"gpu_sconv_step");
        g_cp_sconv_batch = make_core_pso(dev, lib, @"gpu_sconv_batch");
        g_cp_l2_batch = make_core_pso(dev, lib, @"gpu_l2_clip_batch");
        g_cp_l2clip = make_core_pso(dev, lib, @"gpu_l2_clip");
        g_cp_kv_bf16 = make_core_pso(dev, lib, @"gpu_kv_store_bf16");
        g_cp_kv_q4 = make_core_pso(dev, lib, @"gpu_kv_store_q4");
        g_cp_kv_bf16_batch = make_core_pso(dev, lib, @"gpu_kv_store_bf16_batch");
        g_cp_kv_q4_batch = make_core_pso(dev, lib, @"gpu_kv_store_q4_batch");
        g_cp_pack = make_core_pso(dev, lib, @"gpu_pack_rows");
        g_cp_mlp_res = make_core_pso(dev, lib, @"gpu_mlp_res_batch");
        g_cp_bank_msg = make_core_pso(dev, lib, @"gpu_bank_msg_batch");
        g_cp_q4_attn = make_core_pso(dev, lib, @"gpu_q4_attn_gated");
        g_cp_q4_attn_split = make_core_pso(dev, lib, @"gpu_q4_attn_split");
        g_cp_q4_attn_reduce = make_core_pso(dev, lib, @"gpu_q4_attn_reduce");
        g_cp_add = make_core_pso(dev, lib, @"gpu_add_vec");
        g_cp_copy = make_core_pso(dev, lib, @"gpu_copy_vec");
        g_cp_route = make_core_pso(dev, lib, @"gpu_route_topk");
        g_cp_route_batch = make_core_pso(dev, lib, @"gpu_route_topk_batch");
        g_cp_moe_prep = make_core_pso(dev, lib, @"gpu_moe_prep_mm32");
        g_cp_moe_gather = make_core_pso(dev, lib, @"gpu_moe_gather_x");
        g_cp_nvfp4_ind = make_core_pso(dev, lib, @"nvfp4_moe_indirect");
        g_cp_bf16_ind = make_core_pso(dev, lib, @"bf16_moe_indirect");
        if (g_core_ggml_src) {
            g_cp_ggml_ind[16] = make_core_pso(dev, lib, @"iq2_xxs_moe_indirect");
            g_cp_ggml_ind[17] = make_core_pso(dev, lib, @"iq2_xs_moe_indirect");
            g_cp_ggml_ind[19] = make_core_pso(dev, lib, @"iq1_s_moe_indirect");
            g_cp_ggml_ind[22] = make_core_pso(dev, lib, @"iq2_s_moe_indirect");
            g_cp_ggml_ind[40] = make_core_pso(dev, lib, @"ggml_nvfp4_moe_indirect");
            g_cp_ggml_ind[42] = make_core_pso(dev, lib, @"q2_0_moe_indirect");
        }
        if (!g_cp_rms || !g_cp_rms_cur || !g_cp_rms3 || !g_cp_attn_res || !g_cp_loop_comb || !g_cp_loop_up || !g_cp_sconv ||
            !g_cp_l2clip || !g_cp_kv_bf16 || !g_cp_kv_q4 || !g_cp_q4_attn || !g_cp_q4_attn_split || !g_cp_q4_attn_reduce ||
            !g_cp_add || !g_cp_copy || !g_cp_route || !g_cp_nvfp4_ind || !g_cp_bf16_ind) {
            return 0;
        }
        g_ws_buf = [dev newBufferWithLength:4 * 1024 * 1024 options:MTLResourceStorageModeShared];
        g_dummy_buf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        g_core_ready = 1;
        return 1;
    }
}

typedef struct { int dim; int has_w; float eps; } HostRMSParams;
typedef struct { int n_blocks; int dim; float eps; } HostRMSCurParams;
typedef struct { int dim; int shared_w; float eps; } HostRMS3Params;
typedef struct { int dim; int rank; } HostLoopUpParams;
typedef struct { int n_states; int dim; float scale; } HostAttnResParams;
typedef struct { int n_blocks; int dim; float eps; float scale; int block_stride; } HostMLPResBatchParams;
typedef struct { int ch; int K; int n_heads; int static_tap_major; int has_dyn; int has_res; float scale; } HostSConvParams;
typedef struct { int head_dim; int has_scale; float threshold; float mul_tau; } HostL2ClipParams;
typedef struct { int kv_dim; int slot_off; } HostKVBF16Params;
typedef struct { int kv_dim; int byte_off; } HostKVQ4Params;
typedef struct {
    int heads; int kv_heads; int head_dim; int d_rel; int rel_limit;
    int is_swa; int window; int pos; int start_pos; float inv_sqrt_d;
} HostBF16AttnParams;
typedef struct {
    int heads; int kv_heads; int head_dim; int d_rel; int rel_limit;
    int pos; int start_pos; float inv_sqrt_d;
} HostQ4AttnParams;
typedef struct {
    int heads; int kv_heads; int head_dim; int d_rel; int rel_limit;
    int pos; int start_pos; int n_splits; float inv_sqrt_d;
} HostQ4AttnSplitParams;

static void encode_q4_attn(id<MTLComputeCommandEncoder> enc,
                           size_t q_off, size_t r_off, size_t sink_off, size_t gate_off,
                           id<MTLBuffer> rpb, id<MTLBuffer> kb, id<MTLBuffer> vb,
                           size_t attn_out_off, size_t split_scratch_off,
                           int heads, int kv_heads, int head_dim, int d_rel, int rel_limit,
                           int pos, int start_pos, float inv_sqrt_d) {
    int n_ctx = pos - start_pos + 1;
    if (n_ctx <= 256) {
        HostQ4AttnParams ap = {heads, kv_heads, head_dim, d_rel, rel_limit, pos, start_pos, inv_sqrt_d};
        [enc setComputePipelineState:g_cp_q4_attn];
        [enc setBuffer:g_ws_buf offset:q_off atIndex:0];
        [enc setBuffer:g_ws_buf offset:r_off atIndex:1];
        [enc setBuffer:g_ws_buf offset:sink_off atIndex:2];
        [enc setBuffer:g_ws_buf offset:gate_off atIndex:3];
        [enc setBuffer:rpb offset:0 atIndex:4];
        [enc setBuffer:kb offset:0 atIndex:5];
        [enc setBuffer:vb offset:0 atIndex:6];
        [enc setBuffer:g_ws_buf offset:attn_out_off atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        int n_splits = (n_ctx + 255) / 256;
        if (n_splits > 32) n_splits = 32;
        HostQ4AttnSplitParams sp = {heads, kv_heads, head_dim, d_rel, rel_limit, pos, start_pos, n_splits, inv_sqrt_d};
        [enc setComputePipelineState:g_cp_q4_attn_split];
        [enc setBuffer:g_ws_buf offset:q_off atIndex:0];
        [enc setBuffer:g_ws_buf offset:r_off atIndex:1];
        [enc setBuffer:g_ws_buf offset:sink_off atIndex:2];
        [enc setBuffer:rpb offset:0 atIndex:3];
        [enc setBuffer:kb offset:0 atIndex:4];
        [enc setBuffer:vb offset:0 atIndex:5];
        [enc setBuffer:g_ws_buf offset:split_scratch_off atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)n_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:g_cp_q4_attn_reduce];
        [enc setBuffer:g_ws_buf offset:split_scratch_off atIndex:0];
        [enc setBuffer:g_ws_buf offset:gate_off atIndex:1];
        [enc setBuffer:g_ws_buf offset:attn_out_off atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}
typedef struct { int n; int k; int has_bias; float scale; } HostRouteParams;
typedef struct { int rows; int cols; int is_w2; } HostMoeIndParams;
typedef struct { int rows; int cols; int is_w2; int split_gate_up; } HostGGMLMoeIndParams;
typedef struct { int total; float gate_beta; float up_beta; } HostSituParams;
typedef struct { int k; int hidden; } HostWSumParams;

static void enc_rms(id<MTLComputeCommandEncoder> enc,
                    id<MTLBuffer> x, size_t x_off,
                    void *w_h, id<MTLBuffer> out, size_t out_off,
                    int n_vecs, int dim, float eps) {
    HostRMSParams rp = {dim, w_h != NULL ? 1 : 0, eps};
    id<MTLBuffer> wb = w_h ? (__bridge id<MTLBuffer>)w_h : g_dummy_buf;
    [enc setComputePipelineState:g_cp_rms];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:wb offset:0 atIndex:1];
    [enc setBuffer:out offset:out_off atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_vecs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_copy(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> src, size_t src_off,
                     id<MTLBuffer> dst, size_t dst_off, int n) {
    [enc setComputePipelineState:g_cp_copy];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 127) / 128), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_add(id<MTLComputeCommandEncoder> enc,
                    id<MTLBuffer> a, size_t a_off,
                    id<MTLBuffer> b, size_t b_off,
                    id<MTLBuffer> out, size_t out_off, int n) {
    [enc setComputePipelineState:g_cp_add];
    [enc setBuffer:a offset:a_off atIndex:0];
    [enc setBuffer:b offset:b_off atIndex:1];
    [enc setBuffer:out offset:out_off atIndex:2];
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 127) / 128), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_rms_cur(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> ws, size_t blocks_off, size_t cur_off,
                        size_t out_off, int n_blocks, int dim, float eps) {
    HostRMSCurParams rp = {n_blocks, dim, eps};
    [enc setComputePipelineState:g_cp_rms_cur];
    [enc setBuffer:ws offset:blocks_off atIndex:0];
    [enc setBuffer:ws offset:cur_off atIndex:1];
    [enc setBuffer:ws offset:out_off atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_blocks + 1), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_rms3(id<MTLComputeCommandEncoder> enc,
                     id<MTLBuffer> ws, size_t x0_off, size_t x1_off, size_t x2_off,
                     void *w0_h, void *w1_h, void *w2_h, int shared_w,
                     size_t out_off, int dim, float eps) {
    HostRMS3Params rp = {dim, shared_w, eps};
    id<MTLBuffer> b0 = (__bridge id<MTLBuffer>)w0_h;
    id<MTLBuffer> b1 = shared_w ? b0 : (__bridge id<MTLBuffer>)w1_h;
    id<MTLBuffer> b2 = shared_w ? b0 : (__bridge id<MTLBuffer>)w2_h;
    [enc setComputePipelineState:g_cp_rms3];
    [enc setBuffer:ws offset:x0_off atIndex:0];
    [enc setBuffer:ws offset:x1_off atIndex:1];
    [enc setBuffer:ws offset:x2_off atIndex:2];
    [enc setBuffer:b0 offset:0 atIndex:3];
    [enc setBuffer:b1 offset:0 atIndex:4];
    [enc setBuffer:b2 offset:0 atIndex:5];
    [enc setBuffer:ws offset:out_off atIndex:6];
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_attn_res(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> ws, size_t states_off, int n_states,
                         size_t normed_off, void *q_h, int n_q,
                         size_t out_off, int dim, float eps) {
    enc_rms(enc, ws, states_off, NULL, ws, normed_off, n_states, dim, eps);
    HostAttnResParams ap = {n_states, dim, 1.0f / sqrtf((float)dim)};
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_h;
    [enc setComputePipelineState:g_cp_attn_res];
    [enc setBuffer:ws offset:normed_off atIndex:0];
    [enc setBuffer:qb offset:0 atIndex:1];
    [enc setBuffer:ws offset:out_off atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_attn_res_cur(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> ws, size_t blocks_off, int n_blocks, size_t cur_off,
                             size_t normed_off, void *q_h, int n_q,
                             size_t out_off, int dim, float eps) {
    enc_rms_cur(enc, ws, blocks_off, cur_off, normed_off, n_blocks, dim, eps);
    HostAttnResParams ap = {n_blocks + 1, dim, 1.0f / sqrtf((float)dim)};
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_h;
    [enc setComputePipelineState:g_cp_attn_res];
    [enc setBuffer:ws offset:normed_off atIndex:0];
    [enc setBuffer:qb offset:0 atIndex:1];
    [enc setBuffer:ws offset:out_off atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_q, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_loop_ctrl(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> ws,
                          size_t cur_off, size_t msg_off, size_t out_off,
                          size_t gate_in_off, size_t gate_off, size_t gain_off, size_t forget_off,
                          const GPUMatRef *down, const GPUMatRef *gain, const GPUMatRef *forget,
                          int dim, float eps) {
    // 1 dispatch normalizes [cur, msg] -> gate_in[0..2*dim]
    enc_rms_cur(enc, ws, cur_off, msg_off, gate_in_off, 1, dim, eps);
    metal_encode_matvec_ext(enc, down->raw_buf, down->scale_buf, ws, gate_in_off, ws, gate_off,
                            down->rows, down->cols, down->kind, down->global_scale);
    if (gain->kind == 1 && forget->kind == 1 && down->rows <= 256) {
        HostLoopUpParams lp = {dim, down->rows};
        id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gain->raw_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)forget->raw_buf;
        [enc setComputePipelineState:g_cp_loop_up];
        [enc setBuffer:gb offset:0 atIndex:0];
        [enc setBuffer:fb offset:0 atIndex:1];
        [enc setBuffer:ws offset:gate_off atIndex:2];
        [enc setBuffer:ws offset:cur_off atIndex:3];
        [enc setBuffer:ws offset:msg_off atIndex:4];
        [enc setBuffer:ws offset:out_off atIndex:5];
        [enc setBytes:&lp length:sizeof(lp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((dim + 7) / 8), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        metal_encode_matvec_ext(enc, gain->raw_buf, gain->scale_buf, ws, gate_off, ws, gain_off,
                                gain->rows, gain->cols, gain->kind, gain->global_scale);
        metal_encode_matvec_ext(enc, forget->raw_buf, forget->scale_buf, ws, gate_off, ws, forget_off,
                                forget->rows, forget->cols, forget->kind, forget->global_scale);
        [enc setComputePipelineState:g_cp_loop_comb];
        [enc setBuffer:ws offset:cur_off atIndex:0];
        [enc setBuffer:ws offset:msg_off atIndex:1];
        [enc setBuffer:ws offset:gain_off atIndex:2];
        [enc setBuffer:ws offset:forget_off atIndex:3];
        [enc setBuffer:ws offset:out_off atIndex:4];
        [enc setBytes:&dim length:sizeof(dim) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((dim + 127) / 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void enc_loop_ctrl_batch(id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> cur_b, size_t cur_off,
                                id<MTLBuffer> msg_b, size_t msg_off,
                                id<MTLBuffer> out_b, size_t out_off,
                                id<MTLBuffer> rms_a, size_t ra_off,
                                id<MTLBuffer> rms_b, size_t rb_off,
                                id<MTLBuffer> gate_b, size_t gate_off,
                                const GPUMatRef *down, const GPUMatRef *gain, const GPUMatRef *forget,
                                int n_tok, int dim, float eps) {
    enc_rms(enc, cur_b, cur_off, NULL, rms_a, ra_off, n_tok, dim, eps);
    enc_rms(enc, msg_b, msg_off, NULL, rms_b, rb_off, n_tok, dim, eps);
    int rank = down->rows;
    metal_encode_q8_gemm_slice_ext(enc, down->raw_buf, down->scale_buf,
                                   rms_a, ra_off, gate_b, gate_off,
                                   rank, dim, n_tok, down->cols, 0, 0);
    metal_encode_q8_gemm_slice_ext(enc, down->raw_buf, down->scale_buf,
                                   rms_b, rb_off, gate_b, gate_off,
                                   rank, dim, n_tok, down->cols, dim, 1);
    HostLoopUpParams lp = {dim, rank};
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gain->raw_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)forget->raw_buf;
    [enc setComputePipelineState:g_cp_loop_up_batch];
    [enc setBuffer:gb offset:0 atIndex:0];
    [enc setBuffer:fb offset:0 atIndex:1];
    [enc setBuffer:gate_b offset:gate_off atIndex:2];
    [enc setBuffer:cur_b offset:cur_off atIndex:3];
    [enc setBuffer:msg_b offset:msg_off atIndex:4];
    [enc setBuffer:out_b offset:out_off atIndex:5];
    [enc setBytes:&lp length:sizeof(lp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((dim + 7) / 8), (NSUInteger)n_tok, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_loop_ctrl_f32_batch(id<MTLComputeCommandEncoder> enc,
                                    id<MTLBuffer> cur_b, size_t cur_off,
                                    id<MTLBuffer> msg_b, size_t msg_off,
                                    id<MTLBuffer> out_b, size_t out_off,
                                    id<MTLBuffer> rms_a, size_t ra_off,
                                    id<MTLBuffer> rms_b, size_t rb_off,
                                    id<MTLBuffer> gate_b, size_t gate_off,
                                    const GPUMatRef *down, const GPUMatRef *gain, const GPUMatRef *forget,
                                    int n_tok, int dim, float eps) {
    if (g_cp_loop_f32_down && g_cp_loop_f32_up && down->rows <= 64) {
        enc_rms(enc, cur_b, cur_off, NULL, rms_a, ra_off, n_tok, dim, eps);
        enc_rms(enc, msg_b, msg_off, NULL, rms_b, rb_off, n_tok, dim, eps);
        struct { int dim; int rank; int n_tok; } tp = {dim, down->rows, n_tok};
        [enc setComputePipelineState:g_cp_loop_f32_down];
        [enc setBuffer:(__bridge id<MTLBuffer>)down->raw_buf offset:0 atIndex:0];
        [enc setBuffer:rms_a offset:ra_off atIndex:1];
        [enc setBuffer:rms_b offset:rb_off atIndex:2];
        [enc setBuffer:gate_b offset:gate_off atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((down->rows + 7) / 8), (NSUInteger)((n_tok + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:g_cp_loop_f32_up];
        [enc setBuffer:(__bridge id<MTLBuffer>)gain->raw_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)forget->raw_buf offset:0 atIndex:1];
        [enc setBuffer:gate_b offset:gate_off atIndex:2];
        [enc setBuffer:cur_b offset:cur_off atIndex:3];
        [enc setBuffer:msg_b offset:msg_off atIndex:4];
        [enc setBuffer:out_b offset:out_off atIndex:5];
        [enc setBytes:&tp length:sizeof(tp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((dim + 31) / 32), (NSUInteger)((n_tok + 31) / 32), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    struct { int dim; int rank; float eps; } lp = {dim, down->rows, eps};
    [enc setComputePipelineState:g_cp_loop_f32];
    [enc setBuffer:(__bridge id<MTLBuffer>)down->raw_buf offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)gain->raw_buf offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)forget->raw_buf offset:0 atIndex:2];
    [enc setBuffer:cur_b offset:cur_off atIndex:3];
    [enc setBuffer:msg_b offset:msg_off atIndex:4];
    [enc setBuffer:out_b offset:out_off atIndex:5];
    [enc setBytes:&lp length:sizeof(lp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_pack_rows(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> src, size_t src_off,
                          id<MTLBuffer> dst, size_t dst_off,
                          int nb, int len, int src_stride, int src_elem_off, int dst_stride);

static void enc_loop_ctrl_bf16_batch(id<MTLComputeCommandEncoder> enc,
                                     id<MTLBuffer> cur_b, size_t cur_off,
                                     id<MTLBuffer> msg_b, size_t msg_off,
                                     id<MTLBuffer> out_b, size_t out_off,
                                     id<MTLBuffer> rms_a, size_t ra_off,
                                     id<MTLBuffer> rms_b, size_t rb_off,
                                     id<MTLBuffer> gate_b, size_t gate_off,
                                     id<MTLBuffer> cat_b, size_t cat_off,
                                     const GPUMatRef *down, const GPUMatRef *gain, const GPUMatRef *forget,
                                     int n_tok, int dim, float eps) {
    enc_rms(enc, cur_b, cur_off, NULL, rms_a, ra_off, n_tok, dim, eps);
    enc_rms(enc, msg_b, msg_off, NULL, rms_b, rb_off, n_tok, dim, eps);
    enc_pack_rows(enc, rms_a, ra_off, cat_b, cat_off, n_tok, dim, dim, 0, 2 * dim);
    enc_pack_rows(enc, rms_b, rb_off, cat_b, cat_off + (size_t)dim * sizeof(float), n_tok, dim, dim, 0, 2 * dim);
    metal_encode_bf16_multi_ext(enc, down->raw_buf, cat_b, cat_off, gate_b, gate_off, down->rows, 2 * dim, n_tok);
    HostLoopUpParams lp = {dim, down->rows};
    id<MTLBuffer> gb = (__bridge id<MTLBuffer>)gain->raw_buf;
    id<MTLBuffer> fb = (__bridge id<MTLBuffer>)forget->raw_buf;
    [enc setComputePipelineState:g_cp_loop_up_batch];
    [enc setBuffer:gb offset:0 atIndex:0];
    [enc setBuffer:fb offset:0 atIndex:1];
    [enc setBuffer:gate_b offset:gate_off atIndex:2];
    [enc setBuffer:cur_b offset:cur_off atIndex:3];
    [enc setBuffer:msg_b offset:msg_off atIndex:4];
    [enc setBuffer:out_b offset:out_off atIndex:5];
    [enc setBytes:&lp length:sizeof(lp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((dim + 7) / 8), (NSUInteger)n_tok, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_sconv_res(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> cur_b, size_t cur_off,
                          void *static_w_h, id<MTLBuffer> dyn_b, size_t dyn_off, int has_dyn,
                          void *hist_h, id<MTLBuffer> out_b, size_t out_off,
                          id<MTLBuffer> res_b, size_t res_off, int has_res,
                          int ch, int K, int n_heads, int static_tap_major) {
    int mult = has_dyn ? 2 : 1;
    float sc = 1.0f / sqrtf((float)(mult * K + 1));
    HostSConvParams sp = {ch, K, n_heads, static_tap_major, has_dyn, has_res, sc};
    id<MTLBuffer> sw = (__bridge id<MTLBuffer>)static_w_h;
    id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hist_h;
    [enc setComputePipelineState:g_cp_sconv];
    [enc setBuffer:cur_b offset:cur_off atIndex:0];
    [enc setBuffer:sw offset:0 atIndex:1];
    [enc setBuffer:(has_dyn ? dyn_b : g_dummy_buf) offset:(has_dyn ? dyn_off : 0) atIndex:2];
    [enc setBuffer:hb offset:0 atIndex:3];
    [enc setBuffer:out_b offset:out_off atIndex:4];
    [enc setBuffer:(has_res ? res_b : g_dummy_buf) offset:(has_res ? res_off : 0) atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ch + 127) / 128), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_sconv(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> cur_b, size_t cur_off,
                      void *static_w_h, id<MTLBuffer> dyn_b, size_t dyn_off, int has_dyn,
                      void *hist_h, id<MTLBuffer> out_b, size_t out_off,
                      int ch, int K, int n_heads, int static_tap_major) {
    enc_sconv_res(enc, cur_b, cur_off, static_w_h, dyn_b, dyn_off, has_dyn,
                  hist_h, out_b, out_off, g_dummy_buf, 0, 0, ch, K, n_heads, static_tap_major);
}

typedef struct {
    int ch, K, n_heads, static_tap_major, has_dyn, nb, in_stride, dyn_stride, has_res, res_stride;
    float scale;
} HostSConvBatchParams;

static void enc_sconv_batch(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> cur_b, size_t cur_off, int in_stride,
                            void *static_w_h, id<MTLBuffer> dyn_b, size_t dyn_off, int has_dyn, int dyn_stride,
                            void *hist_h, id<MTLBuffer> out_b, size_t out_off,
                            id<MTLBuffer> res_b, size_t res_off, int has_res, int res_stride,
                            int ch, int K, int n_heads, int static_tap_major, int nb) {
    if (!g_cp_sconv_batch || nb <= 0) return;
    int mult = has_dyn ? 2 : 1;
    HostSConvBatchParams sp = {ch, K, n_heads, static_tap_major, has_dyn, nb, in_stride, dyn_stride,
                               has_res, res_stride, 1.0f / sqrtf((float)(mult * K + 1))};
    id<MTLBuffer> sw = (__bridge id<MTLBuffer>)static_w_h;
    id<MTLBuffer> hb = (__bridge id<MTLBuffer>)hist_h;
    if (!res_b) res_b = cur_b;
    [enc setComputePipelineState:g_cp_sconv_batch];
    [enc setBuffer:cur_b offset:cur_off atIndex:0];
    [enc setBuffer:sw offset:0 atIndex:1];
    [enc setBuffer:dyn_b offset:dyn_off atIndex:2];
    [enc setBuffer:hb offset:0 atIndex:3];
    [enc setBuffer:out_b offset:out_off atIndex:4];
    [enc setBuffer:res_b offset:res_off atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((ch + 127) / 128), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct {
    int head_dim, has_scale, use_tau, stride, n_heads;
    float threshold;
} HostL2BatchParams;

static void enc_l2_batch(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x_b, size_t x_off, void *scale_h,
                         const float *taus, int n_tok, int n_heads, int head_dim, int stride,
                         float threshold, int use_tau) {
    if (!g_cp_l2_batch || n_tok <= 0 || n_heads <= 0) return;
    HostL2BatchParams lp = {head_dim, scale_h != NULL ? 1 : 0, use_tau, stride, n_heads, threshold};
    id<MTLBuffer> sb = scale_h ? (__bridge id<MTLBuffer>)scale_h : g_dummy_buf;
    float dummy = 1.0f;
    [enc setComputePipelineState:g_cp_l2_batch];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sb offset:0 atIndex:1];
    if (use_tau && taus) {
        [enc setBytes:taus length:(NSUInteger)n_tok * sizeof(float) atIndex:2];
    } else {
        [enc setBytes:&dummy length:sizeof(dummy) atIndex:2];
    }
    [enc setBytes:&lp length:sizeof(lp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, (NSUInteger)n_tok, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct { int kv_dim; int pos0; int is_swa; int window; int nb; } HostKVBF16BatchParams;
typedef struct { int kv_dim; int q4_bytes; int pos0; int nb; } HostKVQ4BatchParams;
typedef struct { int nb; int len; int src_stride; int src_off; int dst_stride; } HostPackParams;

static void enc_pack_rows(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> src, size_t src_off,
                          id<MTLBuffer> dst, size_t dst_off,
                          int nb, int len, int src_stride, int src_elem_off, int dst_stride) {
    if (!g_cp_pack || nb <= 0 || len <= 0) return;
    HostPackParams p = {nb, len, src_stride, src_elem_off, dst_stride};
    [enc setComputePipelineState:g_cp_pack];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((len + 127) / 128), (NSUInteger)nb, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_kv_store_batch(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> k, size_t k_off,
                               id<MTLBuffer> v, size_t v_off,
                               id<MTLBuffer> kc, id<MTLBuffer> vc,
                               int kv_dim, int q4_bytes, int pos0, int nb,
                               int is_swa, int window, int is_q4) {
    if (nb <= 0) return;
    if (is_q4) {
        if (!g_cp_kv_q4_batch || q4_bytes <= 0) return;
        HostKVQ4BatchParams p = {kv_dim, q4_bytes, pos0, nb};
        [enc setComputePipelineState:g_cp_kv_q4_batch];
        [enc setBuffer:k offset:k_off atIndex:0];
        [enc setBuffer:v offset:v_off atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(kv_dim / 32), 2, (NSUInteger)nb)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        if (!g_cp_kv_bf16_batch) return;
        HostKVBF16BatchParams p = {kv_dim, pos0, is_swa, window, nb};
        [enc setComputePipelineState:g_cp_kv_bf16_batch];
        [enc setBuffer:k offset:k_off atIndex:0];
        [enc setBuffer:v offset:v_off atIndex:1];
        [enc setBuffer:kc offset:0 atIndex:2];
        [enc setBuffer:vc offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kv_dim + 127) / 128), (NSUInteger)nb, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void enc_l2clip(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_b, size_t x_off,
                       void *scale_h, int n_heads, int head_dim,
                       float threshold, float mul_tau) {
    HostL2ClipParams lp = {head_dim, scale_h != NULL ? 1 : 0, threshold, mul_tau};
    id<MTLBuffer> sb = scale_h ? (__bridge id<MTLBuffer>)scale_h : g_dummy_buf;
    [enc setComputePipelineState:g_cp_l2clip];
    [enc setBuffer:x_b offset:x_off atIndex:0];
    [enc setBuffer:sb offset:0 atIndex:1];
    [enc setBytes:&lp length:sizeof(lp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int metal_core_run_passes_ex(const GPUCoreConfig *cfg,
                                     const GPUCoreLayer *layers,
                                     const GPUCoreSlot *slots,
                                     int n_layers,
                                     int num_passes,
                                     void **expert_res_handles,
                                     int n_expert_res,
                                     const float *cur_in,
                                     const float *prelude_blocks,
                                     int n_prelude_blocks,
                                     int pos,
                                     float tau,
                                     float *cur_out,
                                     float *blocks_out,
                                     int *out_n_blocks,
                                     float *cap23_out,
                                     float *cap41_out) {
    if (!g_core_ready || n_layers <= 0 || num_passes <= 0) return 0;
    int hidden = cfg->hidden;
    int heads = cfg->heads;
    int kv_heads = cfg->kv_heads;
    int head_dim = cfg->head_dim;
    int q_dim = heads * head_dim;
    int kv_dim = kv_heads * head_dim;
    int r_dim = heads * cfg->d_rel;
    int k_act = cfg->active_experts;
    int inter = cfg->inter;
    size_t hidden_b = (size_t)hidden * sizeof(float);

    // Workspace layout inside g_ws_buf (all 256-byte aligned)
    size_t off = 0;
    size_t prelude_off   = off; off = align256c(off + hidden_b);
    size_t pblocks_off   = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t blocks_off    = off; off = align256c(off + (size_t)16 * hidden_b); // [0..n_blocks-1] + cur at [n_blocks]
    size_t bank_off      = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t normed_st_off = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t cur_off       = off; off = align256c(off + hidden_b);
    size_t inp_sa_off    = off; off = align256c(off + hidden_b);
    size_t ffn_inp_off   = off; off = align256c(off + hidden_b);
    size_t msgs_off      = off; off = align256c(off + (size_t)4 * hidden_b);
    size_t in_qkv_off    = off; off = align256c(off + (size_t)3 * hidden_b); // [inQ, inK, inV]
    size_t norm_qkv_off  = off; off = align256c(off + (size_t)3 * hidden_b);
    size_t ffn_in_off    = off; off = align256c(off + hidden_b);
    size_t normed_mlp_off= off; off = align256c(off + hidden_b);
    size_t gate_in_off   = off; off = align256c(off + (size_t)2 * hidden_b);
    size_t ctrl_gate_off = off; off = align256c(off + (size_t)512 * sizeof(float));
    size_t ctrl_gain_off = off; off = align256c(off + hidden_b);
    size_t ctrl_forg_off = off; off = align256c(off + hidden_b);
    size_t q_pack_off    = off; off = align256c(off + (size_t)(2 * q_dim + 2 * kv_dim + r_dim + heads + 64) * sizeof(float));
    size_t k_pack_off    = off; off = align256c(off + (size_t)(kv_dim + kv_heads * cfg->sconv_k + 64) * sizeof(float));
    size_t v_pack_off    = off; off = align256c(off + (size_t)(kv_dim + kv_heads * cfg->sconv_k + 64) * sizeof(float));
    size_t k_conv_off    = off; off = align256c(off + (size_t)kv_dim * sizeof(float));
    size_t v_conv_off    = off; off = align256c(off + (size_t)kv_dim * sizeof(float));
    size_t attn_out_off  = off; off = align256c(off + (size_t)q_dim * sizeof(float));
    size_t split_scr_off = off; off = align256c(off + (size_t)heads * 32 * (2 + head_dim) * sizeof(float));
    size_t wo_out_off    = off; off = align256c(off + hidden_b);
    size_t attn_conv_off = off; off = align256c(off + hidden_b);
    size_t router_off    = off; off = align256c(off + (size_t)cfg->experts * sizeof(float));
    size_t ids_off       = off; off = align256c(off + (size_t)k_act * sizeof(int));
    size_t weights_off   = off; off = align256c(off + (size_t)k_act * sizeof(float));
    size_t w13_off       = off; off = align256c(off + (size_t)k_act * 2 * inter * sizeof(float));
    size_t act_off       = off; off = align256c(off + (size_t)k_act * inter * sizeof(float));
    size_t w2_off        = off; off = align256c(off + (size_t)k_act * hidden_b);
    size_t moe_out_off   = off; off = align256c(off + hidden_b);
    size_t mlp_conv_off  = off; off = align256c(off + hidden_b);
    size_t cap23_off     = off; off = align256c(off + hidden_b);
    size_t cap41_off     = off; off = align256c(off + hidden_b);
    (void)off;

    uint8_t *ws = (uint8_t *)[g_ws_buf contents];
    memcpy(ws + prelude_off, cur_in, hidden_b);
    memcpy(ws + cur_off, cur_in, hidden_b);
    if (n_prelude_blocks > 0) {
        memcpy(ws + pblocks_off, prelude_blocks, (size_t)n_prelude_blocks * hidden_b);
        memcpy(ws + blocks_off, prelude_blocks, (size_t)n_prelude_blocks * hidden_b);
    }

    int n_blocks = n_prelude_blocks;
    int n_bank = 0;

    @autoreleasepool {
        id<MTLCommandQueue> queue = metal_get_queue();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        // Mark all core expert MTLBuffers resident for indirect GPU pointer access (cached array!)
        if (n_expert_res > 0) {
            if (n_expert_res > g_res_cache_cap) {
                free(g_res_cache);
                g_res_cache = (id<MTLResource> __unsafe_unretained *)malloc((size_t)n_expert_res * sizeof(id<MTLResource>));
                g_res_cache_cap = n_expert_res;
            }
            for (int i = 0; i < n_expert_res; i++) {
                g_res_cache[i] = (__bridge id<MTLResource>)expert_res_handles[i];
            }
            [enc useResources:g_res_cache count:(NSUInteger)n_expert_res usage:MTLResourceUsageRead];
        }

        id<MTLBuffer> fp8_lut = metal_get_fp8_lut();
        id<MTLComputePipelineState> p_situ = metal_get_situ_pso();
        id<MTLComputePipelineState> p_wsum = metal_get_wsum_pso();
        id<MTLComputePipelineState> p_bf16_attn = metal_get_attn_pso();

        for (int pass = 0; pass < num_passes; pass++) {
            if (pass > 0) {
                int bank_start = n_prelude_blocks + 1;
                n_bank = n_blocks - bank_start;
                for (int b = 0; b < n_bank; b++) {
                    enc_copy(enc, g_ws_buf, blocks_off + (size_t)(bank_start + b) * hidden_b,
                             g_ws_buf, bank_off + (size_t)b * hidden_b, hidden);
                }
                // bankOut = cur at bank[n_bank]
                enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, bank_off + (size_t)n_bank * hidden_b, hidden);
                // cur = prelude
                enc_copy(enc, g_ws_buf, prelude_off, g_ws_buf, cur_off, hidden);
                // blocks = preludeBlocks
                for (int b = 0; b < n_prelude_blocks; b++) {
                    enc_copy(enc, g_ws_buf, pblocks_off + (size_t)b * hidden_b,
                             g_ws_buf, blocks_off + (size_t)b * hidden_b, hidden);
                }
                n_blocks = n_prelude_blocks;
            }

            for (int li = 0; li < n_layers; li++) {
                const GPUCoreLayer *L = &layers[li];
                const GPUCoreSlot *S = &slots[pass * n_layers + li];
                int has_msg = (pass > 0);
                if (cap23_out && pass == 1 && li == 5) {
                    enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, cap23_off, hidden);
                }
                if (cap41_out && pass == 2 && li == 11) {
                    enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, cap41_off, hidden);
                }

                if (has_msg) {
                    enc_attn_res(enc, g_ws_buf, bank_off, n_bank + 1,
                                 normed_st_off, L->msg_q_buf, 4, msgs_off, hidden, cfg->norm_eps);
                }

                // AttnResMix([blocks..., cur], AttnResQuery) -> inQ, inK, inV (no cur copy!)
                size_t inQ_off = cur_off, inK_off = cur_off, inV_off = cur_off;
                if (L->attn_res_q_buf != NULL) {
                    enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                                     normed_st_off, L->attn_res_q_buf, L->attn_res_nq,
                                     in_qkv_off, hidden, cfg->norm_eps);
                    inQ_off = in_qkv_off;
                    if (L->is_swa) {
                        inK_off = in_qkv_off;
                        inV_off = in_qkv_off;
                    } else {
                        inK_off = in_qkv_off + hidden_b;
                        inV_off = in_qkv_off + 2 * hidden_b;
                    }
                }

                if (has_msg) {
                    // Apply Controllers[0..2] -> write directly into norm_qkv_off, then use as inputs to RMSNorm!
                    // Note: norm_qkv_off -> in_qkv_off (we swap them so zero enc_copy!)
                    enc_loop_ctrl(enc, g_ws_buf, inQ_off, msgs_off, norm_qkv_off,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[0], &L->ctrl_gain[0], &L->ctrl_forget[0], hidden, cfg->norm_eps);
                    enc_loop_ctrl(enc, g_ws_buf, inK_off, msgs_off + hidden_b, norm_qkv_off + hidden_b,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[1], &L->ctrl_gain[1], &L->ctrl_forget[1], hidden, cfg->norm_eps);
                    enc_loop_ctrl(enc, g_ws_buf, inV_off, msgs_off + 2 * hidden_b, norm_qkv_off + 2 * hidden_b,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[2], &L->ctrl_gain[2], &L->ctrl_forget[2], hidden, cfg->norm_eps);
                    inQ_off = norm_qkv_off;
                    inK_off = norm_qkv_off + hidden_b;
                    inV_off = norm_qkv_off + 2 * hidden_b;
                }

                // Attention: RMSNorm + QKV MatVecs (write normalized QKV into qkv_norm_dst which never aliases inQ/K/V)
                size_t qkv_norm_dst = has_msg ? in_qkv_off : norm_qkv_off;
                size_t q_off, gate_off, k_off, v_off, r_off, sink_off;
                size_t k_dyn_off = 0, v_dyn_off = 0;
                int has_dyn = 0;

                if (L->is_swa) {
                    if (!has_msg) {
                        enc_rms(enc, g_ws_buf, inQ_off, L->norm_buf, g_ws_buf, qkv_norm_dst, 1, hidden, cfg->norm_eps);
                        metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                                g_ws_buf, qkv_norm_dst, g_ws_buf, q_pack_off,
                                                L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
                        metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                                g_ws_buf, qkv_norm_dst, g_ws_buf, k_pack_off,
                                                L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
                        metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                                g_ws_buf, qkv_norm_dst, g_ws_buf, v_pack_off,
                                                L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
                    } else {
                        enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                                 L->norm_buf, NULL, NULL, 1, qkv_norm_dst, hidden, cfg->norm_eps);
                        metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                                g_ws_buf, qkv_norm_dst, g_ws_buf, q_pack_off,
                                                L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
                        metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                                g_ws_buf, qkv_norm_dst + hidden_b, g_ws_buf, k_pack_off,
                                                L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
                        metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                                g_ws_buf, qkv_norm_dst + 2 * hidden_b, g_ws_buf, v_pack_off,
                                                L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
                    }
                    q_off    = q_pack_off;
                    gate_off = q_pack_off + (size_t)q_dim * sizeof(float);
                    r_off    = gate_off   + (size_t)q_dim * sizeof(float);
                    sink_off = r_off      + (size_t)r_dim * sizeof(float);
                    k_off    = k_pack_off;
                    v_off    = v_pack_off;
                } else {
                    has_dyn = 1;
                    enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                             L->q_norm_buf, L->k_norm_buf, L->v_norm_buf, 0, qkv_norm_dst, hidden, cfg->norm_eps);
                    metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst, g_ws_buf, q_pack_off,
                                            L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
                    metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst + hidden_b, g_ws_buf, k_pack_off,
                                            L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
                    metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst + 2 * hidden_b, g_ws_buf, v_pack_off,
                                            L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
                    q_off     = q_pack_off;
                    gate_off  = q_pack_off + (size_t)q_dim * sizeof(float);
                    r_off     = gate_off   + (size_t)q_dim * sizeof(float);
                    sink_off  = r_off      + (size_t)r_dim * sizeof(float);
                    k_off     = k_pack_off;
                    k_dyn_off = k_pack_off + (size_t)kv_dim * sizeof(float);
                    v_off     = v_pack_off;
                    v_dyn_off = v_pack_off + (size_t)kv_dim * sizeof(float);
                }

                // KConv & VConv
                enc_sconv(enc, g_ws_buf, k_off, L->k_conv_w_buf, g_ws_buf, k_dyn_off, has_dyn,
                          S->k_conv_hist, g_ws_buf, k_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);
                enc_sconv(enc, g_ws_buf, v_off, L->v_conv_w_buf, g_ws_buf, v_dyn_off, has_dyn,
                          S->v_conv_hist, g_ws_buf, v_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);

                // L2 clip + V per-head RMSNorm + tau scaling
                float mul_tau = (!L->is_swa) ? tau : 1.0f;
                enc_l2clip(enc, g_ws_buf, q_off, L->q_clip_buf, heads, head_dim, cfg->qk_l2_clip, mul_tau);
                enc_l2clip(enc, g_ws_buf, k_conv_off, NULL, kv_heads, head_dim, cfg->qk_l2_clip, 1.0f);
                enc_rms(enc, g_ws_buf, v_conv_off, NULL, g_ws_buf, v_conv_off, kv_heads, head_dim, cfg->norm_eps);
                enc_l2clip(enc, g_ws_buf, r_off, L->rel_clip_buf, heads, cfg->d_rel, cfg->rel_l2_clip, mul_tau);

                // Store KV + Attention + Output Gate
                id<MTLBuffer> kb = (__bridge id<MTLBuffer>)S->kv_k_buf;
                id<MTLBuffer> vb = (__bridge id<MTLBuffer>)S->kv_v_buf;
                id<MTLBuffer> rpb = L->rel_proj_buf ? (__bridge id<MTLBuffer>)L->rel_proj_buf : g_dummy_buf;
                int start_pos = 0;
                if (L->is_swa && pos + 1 > cfg->window) start_pos = pos + 1 - cfg->window;
                float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

                if (S->is_q4) {
                    HostKVQ4Params qp = {kv_dim, pos * S->kv_q4_bytes};
                    [enc setComputePipelineState:g_cp_kv_q4];
                    [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
                    [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
                    [enc setBuffer:kb offset:0 atIndex:2];
                    [enc setBuffer:vb offset:0 atIndex:3];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(kv_dim / 32), 2, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    encode_q4_attn(enc, q_off, r_off, sink_off, gate_off, rpb, kb, vb,
                                   attn_out_off, split_scr_off,
                                   heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                   pos, start_pos, inv_sqrt_d);
                } else {
                    int slot_idx = L->is_swa ? (pos % cfg->window) : pos;
                    HostKVBF16Params bp = {kv_dim, slot_idx * kv_dim};
                    [enc setComputePipelineState:g_cp_kv_bf16];
                    [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
                    [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
                    [enc setBuffer:kb offset:0 atIndex:2];
                    [enc setBuffer:vb offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kv_dim + 127) / 128), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    HostBF16AttnParams ap = {heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                             L->is_swa, cfg->window, pos, start_pos, inv_sqrt_d};
                    [enc setComputePipelineState:p_bf16_attn];
                    [enc setBuffer:g_ws_buf offset:q_off atIndex:0];
                    [enc setBuffer:g_ws_buf offset:r_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:sink_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:gate_off atIndex:3];
                    [enc setBuffer:rpb offset:0 atIndex:4];
                    [enc setBuffer:kb offset:0 atIndex:5];
                    [enc setBuffer:vb offset:0 atIndex:6];
                    [enc setBuffer:g_ws_buf offset:attn_out_off atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // WO + AttnConv + Post-attention residual / block push (fused!)
                metal_encode_matvec_ext(enc, L->wo.raw_buf, L->wo.scale_buf,
                                        g_ws_buf, attn_out_off, g_ws_buf, wo_out_off,
                                        L->wo.rows, L->wo.cols, L->wo.kind, L->wo.global_scale);
                if (L->phys % cfg->attn_res_block_size == 0) {
                    enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, blocks_off + (size_t)n_blocks * hidden_b, hidden);
                    n_blocks++;
                    enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                                  S->attn_conv_hist, g_ws_buf, cur_off, g_dummy_buf, 0, 0, hidden, cfg->sconv_k, 1, 0);
                } else {
                    enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                                  S->attn_conv_hist, g_ws_buf, cur_off, g_ws_buf, cur_off, 1, hidden, cfg->sconv_k, 1, 0);
                }

                // MLP AttnResMix (no cur copy!)
                enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                                 normed_st_off, L->mlp_res_q_buf, 1, ffn_in_off, hidden, cfg->norm_eps);

                size_t mlp_in_off = ffn_in_off;
                if (has_msg) {
                    enc_loop_ctrl(enc, g_ws_buf, ffn_in_off, msgs_off + 3 * hidden_b, norm_qkv_off,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[3], &L->ctrl_gain[3], &L->ctrl_forget[3], hidden, cfg->norm_eps);
                    mlp_in_off = norm_qkv_off;
                }

                // MLPNorm + Router + TopK
                enc_rms(enc, g_ws_buf, mlp_in_off, L->mlp_norm_buf, g_ws_buf, normed_mlp_off, 1, hidden, cfg->norm_eps);
                metal_encode_matvec_ext(enc, L->router.raw_buf, L->router.scale_buf,
                                        g_ws_buf, normed_mlp_off, g_ws_buf, router_off,
                                        L->router.rows, L->router.cols, L->router.kind, L->router.global_scale);

                HostRouteParams rtp = {cfg->experts, k_act, L->router_bias_buf != NULL ? 1 : 0, cfg->route_scale};
                id<MTLBuffer> rbb = L->router_bias_buf ? (__bridge id<MTLBuffer>)L->router_bias_buf : g_dummy_buf;
                [enc setComputePipelineState:g_cp_route];
                [enc setBuffer:g_ws_buf offset:router_off atIndex:0];
                [enc setBuffer:rbb offset:0 atIndex:1];
                [enc setBuffer:g_ws_buf offset:ids_off atIndex:2];
                [enc setBuffer:g_ws_buf offset:weights_off atIndex:3];
                [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // Indirect MoE: W13 -> SiTU -> W2 -> WSum
                id<MTLBuffer> etbl = (__bridge id<MTLBuffer>)L->expert_table_buf;
                HostMoeIndParams mp13 = {2 * inter, hidden, 0};
                HostMoeIndParams mp2  = {hidden, inter, 1};
                if (L->expert_kind == 5) {
                    HostGGMLMoeIndParams gp13 = {2 * inter, hidden, 0, 1};
                    id<MTLComputePipelineState> pso13 = g_cp_ggml_ind[L->w13_ggml_type];
                    [enc setComputePipelineState:pso13];
                    [enc setBuffer:etbl offset:0 atIndex:0];
                    [enc setBuffer:g_ws_buf offset:ids_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:normed_mlp_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:w13_off atIndex:3];
                    [enc setBytes:&gp13 length:sizeof(gp13) atIndex:4];
                    if (L->w13_ggml_type == 40) {
                        [enc setBuffer:fp8_lut offset:0 atIndex:5];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), (NSUInteger)k_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (L->expert_kind == 2) {
                    [enc setComputePipelineState:g_cp_nvfp4_ind];
                    [enc setBuffer:etbl offset:0 atIndex:0];
                    [enc setBuffer:g_ws_buf offset:ids_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:normed_mlp_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:w13_off atIndex:3];
                    [enc setBytes:&mp13 length:sizeof(mp13) atIndex:4];
                    [enc setBuffer:fp8_lut offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), (NSUInteger)k_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:g_cp_bf16_ind];
                    [enc setBuffer:etbl offset:0 atIndex:0];
                    [enc setBuffer:g_ws_buf offset:ids_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:normed_mlp_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:w13_off atIndex:3];
                    [enc setBytes:&mp13 length:sizeof(mp13) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), (NSUInteger)k_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                HostSituParams stp = {k_act * inter, cfg->gate_beta, cfg->up_beta};
                [enc setComputePipelineState:p_situ];
                [enc setBuffer:g_ws_buf offset:w13_off atIndex:0];
                [enc setBuffer:g_ws_buf offset:act_off atIndex:1];
                [enc setBytes:&stp length:sizeof(stp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k_act * inter + 127) / 128), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (L->expert_kind == 5) {
                    HostGGMLMoeIndParams gp2 = {hidden, inter, 1, 0};
                    id<MTLComputePipelineState> pso2 = g_cp_ggml_ind[L->w2_ggml_type];
                    [enc setComputePipelineState:pso2];
                    [enc setBuffer:etbl offset:0 atIndex:0];
                    [enc setBuffer:g_ws_buf offset:ids_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:act_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:w2_off atIndex:3];
                    [enc setBytes:&gp2 length:sizeof(gp2) atIndex:4];
                    if (L->w2_ggml_type == 40) {
                        [enc setBuffer:fp8_lut offset:0 atIndex:5];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), (NSUInteger)k_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (L->expert_kind == 2) {
                    [enc setComputePipelineState:g_cp_nvfp4_ind];
                    [enc setBuffer:etbl offset:0 atIndex:0];
                    [enc setBuffer:g_ws_buf offset:ids_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:act_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:w2_off atIndex:3];
                    [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                    [enc setBuffer:fp8_lut offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), (NSUInteger)k_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:g_cp_bf16_ind];
                    [enc setBuffer:etbl offset:0 atIndex:0];
                    [enc setBuffer:g_ws_buf offset:ids_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:act_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:w2_off atIndex:3];
                    [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), (NSUInteger)k_act, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                HostWSumParams wsp = {k_act, hidden};
                [enc setComputePipelineState:p_wsum];
                [enc setBuffer:g_ws_buf offset:w2_off atIndex:0];
                [enc setBuffer:g_ws_buf offset:weights_off atIndex:1];
                [enc setBuffer:g_ws_buf offset:moe_out_off atIndex:2];
                [enc setBytes:&wsp length:sizeof(wsp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 127) / 128), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // MLPConv + Post-MLP residual (fused in-place into cur_off!)
                enc_sconv_res(enc, g_ws_buf, moe_out_off, L->mlp_conv_w_buf, g_dummy_buf, 0, 0,
                              S->mlp_conv_hist, g_ws_buf, cur_off, g_ws_buf, cur_off, 1, hidden, cfg->sconv_k, 1, 0);
            }
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    memcpy(cur_out, ws + cur_off, hidden_b);
    if (n_blocks > 0) {
        memcpy(blocks_out, ws + blocks_off, (size_t)n_blocks * hidden_b);
    }
    if (cap23_out) memcpy(cap23_out, ws + cap23_off, hidden_b);
    if (cap41_out) memcpy(cap41_out, ws + cap41_off, hidden_b);
    *out_n_blocks = n_blocks;
    return 1;
}

int metal_core_run_passes(const GPUCoreConfig *cfg,
                          const GPUCoreLayer *layers,
                          const GPUCoreSlot *slots,
                          void **expert_res_handles,
                          int n_expert_res,
                          const float *cur_in,
                          const float *prelude_blocks,
                          int n_prelude_blocks,
                          int pos,
                          float tau,
                          float *cur_out,
                          float *blocks_out,
                          int *out_n_blocks,
                          float *cap23_out,
                          float *cap41_out) {
    int n_core = cfg->core_end - cfg->core_start;
    return metal_core_run_passes_ex(cfg, layers, slots, n_core, cfg->num_passes,
                                    expert_res_handles, n_expert_res,
                                    cur_in, prelude_blocks, n_prelude_blocks,
                                    pos, tau, cur_out, blocks_out, out_n_blocks,
                                    cap23_out, cap41_out);
}

int metal_core_run_linear_layers(const GPUCoreConfig *cfg,
                                 const GPUCoreLayer *layers,
                                 const GPUCoreSlot *slots,
                                 int n_layers,
                                 void **expert_res_handles,
                                 int n_expert_res,
                                 const float *cur_in,
                                 const float *blocks_in,
                                 int n_blocks_in,
                                 int pos,
                                 float tau,
                                 float *cur_out,
                                 float *blocks_out,
                                 int *out_n_blocks) {
    return metal_core_run_passes_ex(cfg, layers, slots, n_layers, 1,
                                    expert_res_handles, n_expert_res,
                                    cur_in, blocks_in, n_blocks_in,
                                    pos, tau, cur_out, blocks_out, out_n_blocks,
                                    NULL, NULL);
}

int metal_outer_attn_router(const GPUCoreConfig *cfg,
                            const GPUCoreLayer *L,
                            const GPUCoreSlot *S,
                            const float *cur_in,
                            const float *blocks_in,
                            int n_blocks_in,
                            int pos,
                            float tau,
                            float *ffn_inp_out,
                            float *normed_mlp_out,
                            float *pushed_block_out,
                            int *ids_out,
                            float *weights_out) {
    if (!g_core_ready) return 0;
    int hidden = cfg->hidden;
    int heads = cfg->heads;
    int kv_heads = cfg->kv_heads;
    int head_dim = cfg->head_dim;
    int q_dim = heads * head_dim;
    int kv_dim = kv_heads * head_dim;
    int r_dim = heads * cfg->d_rel;
    int k_act = cfg->active_experts;
    size_t hidden_b = (size_t)hidden * sizeof(float);

    size_t off = 0;
    size_t blocks_off     = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t normed_st_off  = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t cur_off        = off; off = align256c(off + hidden_b);
    size_t in_qkv_off     = off; off = align256c(off + (size_t)3 * hidden_b);
    size_t norm_qkv_off   = off; off = align256c(off + (size_t)3 * hidden_b);
    size_t ffn_in_off     = off; off = align256c(off + hidden_b);
    size_t normed_mlp_off = off; off = align256c(off + hidden_b);
    size_t q_pack_off     = off; off = align256c(off + (size_t)(2 * q_dim + r_dim + heads + 64) * sizeof(float));
    size_t k_pack_off     = off; off = align256c(off + (size_t)(kv_dim + kv_heads * cfg->sconv_k + 64) * sizeof(float));
    size_t v_pack_off     = off; off = align256c(off + (size_t)(kv_dim + kv_heads * cfg->sconv_k + 64) * sizeof(float));
    size_t k_conv_off     = off; off = align256c(off + (size_t)kv_dim * sizeof(float));
    size_t v_conv_off     = off; off = align256c(off + (size_t)kv_dim * sizeof(float));
    size_t attn_out_off   = off; off = align256c(off + (size_t)q_dim * sizeof(float));
    size_t split_scr_off  = off; off = align256c(off + (size_t)heads * 32 * (2 + head_dim) * sizeof(float));
    size_t wo_out_off     = off; off = align256c(off + hidden_b);
    size_t router_off     = off; off = align256c(off + (size_t)cfg->experts * sizeof(float));
    size_t ids_off        = off; off = align256c(off + (size_t)k_act * sizeof(int));
    size_t weights_off    = off; off = align256c(off + (size_t)k_act * sizeof(float));
    (void)off;

    uint8_t *ws = (uint8_t *)[g_ws_buf contents];
    memcpy(ws + cur_off, cur_in, hidden_b);
    if (n_blocks_in > 0) {
        memcpy(ws + blocks_off, blocks_in, (size_t)n_blocks_in * hidden_b);
    }
    int n_blocks = n_blocks_in;
    int push_block = (L->phys % cfg->attn_res_block_size == 0);
    if (push_block && pushed_block_out) {
        memcpy(pushed_block_out, cur_in, hidden_b);
    }

    @autoreleasepool {
        id<MTLCommandQueue> queue = metal_get_queue();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLComputePipelineState> p_bf16_attn = metal_get_attn_pso();

        size_t inQ_off = cur_off, inK_off = cur_off, inV_off = cur_off;
        if (L->attn_res_q_buf != NULL) {
            enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                             normed_st_off, L->attn_res_q_buf, L->attn_res_nq,
                             in_qkv_off, hidden, cfg->norm_eps);
            inQ_off = in_qkv_off;
            if (L->is_swa) {
                inK_off = in_qkv_off;
                inV_off = in_qkv_off;
            } else {
                inK_off = in_qkv_off + hidden_b;
                inV_off = in_qkv_off + 2 * hidden_b;
            }
        }

        size_t q_off, gate_off, k_off, v_off, r_off, sink_off;
        size_t k_dyn_off = 0, v_dyn_off = 0;
        int has_dyn = 0;
        if (L->is_swa) {
            enc_rms(enc, g_ws_buf, inQ_off, L->norm_buf, g_ws_buf, norm_qkv_off, 1, hidden, cfg->norm_eps);
            metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                    g_ws_buf, norm_qkv_off, g_ws_buf, q_pack_off,
                                    L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
            metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                    g_ws_buf, norm_qkv_off, g_ws_buf, k_pack_off,
                                    L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
            metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                    g_ws_buf, norm_qkv_off, g_ws_buf, v_pack_off,
                                    L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
            q_off    = q_pack_off;
            gate_off = q_pack_off + (size_t)q_dim * sizeof(float);
            r_off    = gate_off   + (size_t)q_dim * sizeof(float);
            sink_off = r_off      + (size_t)r_dim * sizeof(float);
            k_off    = k_pack_off;
            v_off    = v_pack_off;
        } else {
            has_dyn = 1;
            enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                     L->q_norm_buf, L->k_norm_buf, L->v_norm_buf, 0, norm_qkv_off, hidden, cfg->norm_eps);
            metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                    g_ws_buf, norm_qkv_off, g_ws_buf, q_pack_off,
                                    L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
            metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                    g_ws_buf, norm_qkv_off + hidden_b, g_ws_buf, k_pack_off,
                                    L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
            metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                    g_ws_buf, norm_qkv_off + 2 * hidden_b, g_ws_buf, v_pack_off,
                                    L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
            q_off     = q_pack_off;
            gate_off  = q_pack_off + (size_t)q_dim * sizeof(float);
            r_off     = gate_off   + (size_t)q_dim * sizeof(float);
            sink_off  = r_off      + (size_t)r_dim * sizeof(float);
            k_off     = k_pack_off;
            k_dyn_off = k_pack_off + (size_t)kv_dim * sizeof(float);
            v_off     = v_pack_off;
            v_dyn_off = v_pack_off + (size_t)kv_dim * sizeof(float);
        }

        enc_sconv(enc, g_ws_buf, k_off, L->k_conv_w_buf, g_ws_buf, k_dyn_off, has_dyn,
                  S->k_conv_hist, g_ws_buf, k_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);
        enc_sconv(enc, g_ws_buf, v_off, L->v_conv_w_buf, g_ws_buf, v_dyn_off, has_dyn,
                  S->v_conv_hist, g_ws_buf, v_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);

        float mul_tau = (!L->is_swa) ? tau : 1.0f;
        enc_l2clip(enc, g_ws_buf, q_off, L->q_clip_buf, heads, head_dim, cfg->qk_l2_clip, mul_tau);
        enc_l2clip(enc, g_ws_buf, k_conv_off, NULL, kv_heads, head_dim, cfg->qk_l2_clip, 1.0f);
        enc_rms(enc, g_ws_buf, v_conv_off, NULL, g_ws_buf, v_conv_off, kv_heads, head_dim, cfg->norm_eps);
        enc_l2clip(enc, g_ws_buf, r_off, L->rel_clip_buf, heads, cfg->d_rel, cfg->rel_l2_clip, mul_tau);

        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)S->kv_k_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)S->kv_v_buf;
        id<MTLBuffer> rpb = L->rel_proj_buf ? (__bridge id<MTLBuffer>)L->rel_proj_buf : g_dummy_buf;
        int start_pos = 0;
        if (L->is_swa && pos + 1 > cfg->window) start_pos = pos + 1 - cfg->window;
        float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

        if (S->is_q4) {
            HostKVQ4Params qp = {kv_dim, pos * S->kv_q4_bytes};
            [enc setComputePipelineState:g_cp_kv_q4];
            [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
            [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
            [enc setBuffer:kb offset:0 atIndex:2];
            [enc setBuffer:vb offset:0 atIndex:3];
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(kv_dim / 32), 2, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            encode_q4_attn(enc, q_off, r_off, sink_off, gate_off, rpb, kb, vb,
                           attn_out_off, split_scr_off,
                           heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                           pos, start_pos, inv_sqrt_d);
        } else {
            int slot_idx = L->is_swa ? (pos % cfg->window) : pos;
            HostKVBF16Params bp = {kv_dim, slot_idx * kv_dim};
            [enc setComputePipelineState:g_cp_kv_bf16];
            [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
            [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
            [enc setBuffer:kb offset:0 atIndex:2];
            [enc setBuffer:vb offset:0 atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kv_dim + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            HostBF16AttnParams ap = {heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                     L->is_swa, cfg->window, pos, start_pos, inv_sqrt_d};
            [enc setComputePipelineState:p_bf16_attn];
            [enc setBuffer:g_ws_buf offset:q_off atIndex:0];
            [enc setBuffer:g_ws_buf offset:r_off atIndex:1];
            [enc setBuffer:g_ws_buf offset:sink_off atIndex:2];
            [enc setBuffer:g_ws_buf offset:gate_off atIndex:3];
            [enc setBuffer:rpb offset:0 atIndex:4];
            [enc setBuffer:kb offset:0 atIndex:5];
            [enc setBuffer:vb offset:0 atIndex:6];
            [enc setBuffer:g_ws_buf offset:attn_out_off atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        metal_encode_matvec_ext(enc, L->wo.raw_buf, L->wo.scale_buf,
                                g_ws_buf, attn_out_off, g_ws_buf, wo_out_off,
                                L->wo.rows, L->wo.cols, L->wo.kind, L->wo.global_scale);
        if (push_block) {
            enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, blocks_off + (size_t)n_blocks * hidden_b, hidden);
            n_blocks++;
            enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                          S->attn_conv_hist, g_ws_buf, cur_off, g_dummy_buf, 0, 0, hidden, cfg->sconv_k, 1, 0);
        } else {
            enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                          S->attn_conv_hist, g_ws_buf, cur_off, g_ws_buf, cur_off, 1, hidden, cfg->sconv_k, 1, 0);
        }

        enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                         normed_st_off, L->mlp_res_q_buf, 1, ffn_in_off, hidden, cfg->norm_eps);
        enc_rms(enc, g_ws_buf, ffn_in_off, L->mlp_norm_buf, g_ws_buf, normed_mlp_off, 1, hidden, cfg->norm_eps);
        metal_encode_matvec_ext(enc, L->router.raw_buf, L->router.scale_buf,
                                g_ws_buf, normed_mlp_off, g_ws_buf, router_off,
                                L->router.rows, L->router.cols, L->router.kind, L->router.global_scale);

        HostRouteParams rtp = {cfg->experts, k_act, L->router_bias_buf != NULL ? 1 : 0, cfg->route_scale};
        id<MTLBuffer> rbb = L->router_bias_buf ? (__bridge id<MTLBuffer>)L->router_bias_buf : g_dummy_buf;
        [enc setComputePipelineState:g_cp_route];
        [enc setBuffer:g_ws_buf offset:router_off atIndex:0];
        [enc setBuffer:rbb offset:0 atIndex:1];
        [enc setBuffer:g_ws_buf offset:ids_off atIndex:2];
        [enc setBuffer:g_ws_buf offset:weights_off atIndex:3];
        [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    memcpy(ffn_inp_out, ws + cur_off, hidden_b);
    memcpy(normed_mlp_out, ws + normed_mlp_off, hidden_b);
    memcpy(ids_out, ws + ids_off, (size_t)k_act * sizeof(int));
    memcpy(weights_out, ws + weights_off, (size_t)k_act * sizeof(float));
    return 1;
}

int metal_core_batch_fail(void) { return g_batch_fail; }

static int ensure_batch_buf(size_t need) {
    if (g_batch_buf != nil && g_batch_cap >= need) return 1;
    id<MTLDevice> dev = metal_get_device();
    if (!dev) return 0;
    size_t cap = (size_t)64 << 20;
    while (cap < need) {
        if (cap >= ((size_t)2048 << 20)) return 0;
        cap *= 2;
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
    if (!buf) return 0;
    if (g_batch_buf != nil && g_batch_cap > 0) {
        memcpy([buf contents], [g_batch_buf contents], g_batch_cap);
    }
    g_batch_buf = buf;
    g_batch_cap = cap;
    return 1;
}

static int g_pipe_cur_idx = 0;
static int g_pipe_n_tok = 0;
static int g_pipe_hidden = 0;
static int g_pipe_n_blocks = 0;
static int g_pipe_n_bank = 0;
static int g_pipe_pre_blocks = 0;
static size_t g_pipe_cur_off[2] = {0, 0};
static size_t g_pipe_blk_off = 0;
static size_t g_pipe_bank_off = 0;
static size_t g_pipe_pre_cur_off = 0;
static size_t g_pipe_pre_blk_off = 0;
static size_t g_pipe_norm_off = 0;
static size_t g_pipe_moe_off = 0;
static size_t g_pipe_ids_off = 0;
static size_t g_pipe_wts_off = 0;
static size_t g_pipe_scratch_off = 0;

static void pipe_init_layout(int hidden) {
    size_t hidden_b = (size_t)hidden * sizeof(float);
    size_t cur_max = (size_t)1024 * hidden_b;
    size_t blk_max = (size_t)1024 * 16 * hidden_b;
    size_t id_max = (size_t)1024 * 16 * sizeof(int);
    size_t wt_max = (size_t)1024 * 16 * sizeof(float);
    size_t off = 0;
    g_pipe_cur_off[0] = off; off = align256c(off + cur_max);
    g_pipe_cur_off[1] = off; off = align256c(off + cur_max);
    g_pipe_blk_off = off; off = align256c(off + blk_max);
    g_pipe_bank_off = off; off = align256c(off + blk_max);
    g_pipe_pre_cur_off = off; off = align256c(off + cur_max);
    g_pipe_pre_blk_off = off; off = align256c(off + blk_max);
    g_pipe_norm_off = off; off = align256c(off + cur_max);
    g_pipe_moe_off = off; off = align256c(off + cur_max);
    g_pipe_ids_off = off; off = align256c(off + id_max);
    g_pipe_wts_off = off; off = align256c(off + wt_max);
    g_pipe_scratch_off = off;
}

int metal_core_pipe_begin(const GPUCoreConfig *cfg, int n_tok, const float *curs, int n_blocks, const float *blocks) {
    if (!g_core_ready || !cfg || n_tok <= 0 || n_tok > 1024 || !curs || n_blocks < 0 || n_blocks > 16) return 0;
    pipe_init_layout(cfg->hidden);
    if (!ensure_batch_buf(g_pipe_scratch_off + ((size_t)256 << 20))) return 0;
    g_pipe_n_tok = n_tok;
    g_pipe_hidden = cfg->hidden;
    g_pipe_cur_idx = 0;
    g_pipe_n_blocks = n_blocks;
    g_pipe_n_bank = 0;
    g_pipe_pre_blocks = n_blocks;
    uint8_t *bb = (uint8_t *)[g_batch_buf contents];
    size_t hidden_b = (size_t)cfg->hidden * sizeof(float);
    memcpy(bb + g_pipe_cur_off[0], curs, (size_t)n_tok * hidden_b);
    if (n_blocks > 0 && blocks) {
        for (int tok = 0; tok < n_tok; tok++) {
            size_t bo = (size_t)tok * 16 * hidden_b;
            memcpy(bb + g_pipe_blk_off + bo, (const uint8_t *)blocks + bo, (size_t)n_blocks * hidden_b);
        }
    }
    return 1;
}

void metal_core_pipe_save_prelude(void) {
    if (!g_batch_buf || g_pipe_n_tok <= 0) return;
    uint8_t *bb = (uint8_t *)[g_batch_buf contents];
    size_t hidden_b = (size_t)g_pipe_hidden * sizeof(float);
    memcpy(bb + g_pipe_pre_cur_off, bb + g_pipe_cur_off[g_pipe_cur_idx], (size_t)g_pipe_n_tok * hidden_b);
    if (g_pipe_n_blocks > 0) {
        for (int tok = 0; tok < g_pipe_n_tok; tok++) {
            size_t bo = (size_t)tok * 16 * hidden_b;
            memcpy(bb + g_pipe_pre_blk_off + bo, bb + g_pipe_blk_off + bo, (size_t)g_pipe_n_blocks * hidden_b);
        }
    }
    g_pipe_pre_blocks = g_pipe_n_blocks;
}

void metal_core_pipe_next_pass(int push_bank) {
    if (!g_batch_buf || g_pipe_n_tok <= 0) return;
    uint8_t *bb = (uint8_t *)[g_batch_buf contents];
    size_t hidden_b = (size_t)g_pipe_hidden * sizeof(float);
    if (push_bank) {
        int blk_start = g_pipe_pre_blocks + 1;
        int n_blk_bank = (g_pipe_n_blocks > blk_start) ? (g_pipe_n_blocks - blk_start) : 0;
        if (n_blk_bank + 1 > 16) n_blk_bank = 15;
        const uint8_t *cur_src = bb + g_pipe_cur_off[g_pipe_cur_idx];
        for (int tok = 0; tok < g_pipe_n_tok; tok++) {
            uint8_t *dst = bb + g_pipe_bank_off + (size_t)tok * 16 * hidden_b;
            if (n_blk_bank > 0) {
                const uint8_t *blk_src = bb + g_pipe_blk_off + ((size_t)tok * 16 + (size_t)blk_start) * hidden_b;
                memcpy(dst, blk_src, (size_t)n_blk_bank * hidden_b);
            }
            memcpy(dst + (size_t)n_blk_bank * hidden_b, cur_src + (size_t)tok * hidden_b, hidden_b);
        }
        g_pipe_n_bank = n_blk_bank + 1;
    }
    g_pipe_cur_idx = 0;
    memcpy(bb + g_pipe_cur_off[0], bb + g_pipe_pre_cur_off, (size_t)g_pipe_n_tok * hidden_b);
    if (g_pipe_pre_blocks > 0) {
        for (int tok = 0; tok < g_pipe_n_tok; tok++) {
            size_t bo = (size_t)tok * 16 * hidden_b;
            memcpy(bb + g_pipe_blk_off + bo, bb + g_pipe_pre_blk_off + bo, (size_t)g_pipe_pre_blocks * hidden_b);
        }
    }
    g_pipe_n_blocks = g_pipe_pre_blocks;
}

void metal_core_pipe_end(float *curs, int *out_n_blocks, float *blocks) {
    if (!g_batch_buf || g_pipe_n_tok <= 0) return;
    uint8_t *bb = (uint8_t *)[g_batch_buf contents];
    size_t hidden_b = (size_t)g_pipe_hidden * sizeof(float);
    if (curs) {
        memcpy(curs, bb + g_pipe_cur_off[g_pipe_cur_idx], (size_t)g_pipe_n_tok * hidden_b);
    }
    if (out_n_blocks) *out_n_blocks = g_pipe_n_blocks;
    if (blocks && g_pipe_n_blocks > 0) {
        for (int tok = 0; tok < g_pipe_n_tok; tok++) {
            size_t bo = (size_t)tok * 16 * hidden_b;
            memcpy((uint8_t *)blocks + bo, bb + g_pipe_blk_off + bo, (size_t)g_pipe_n_blocks * hidden_b);
        }
    }
}

void metal_core_pipe_ptrs(void **buf_out, size_t *norm_off, size_t *moe_off, size_t *cur_in_off, size_t *cur_out_off, float **norm_ptr, float **moe_ptr) {
    uint8_t *bb = g_batch_buf ? (uint8_t *)[g_batch_buf contents] : NULL;
    if (buf_out) *buf_out = (__bridge void *)g_batch_buf;
    if (norm_off) *norm_off = g_pipe_norm_off;
    if (moe_off) *moe_off = g_pipe_moe_off;
    if (cur_in_off) *cur_in_off = g_pipe_cur_off[g_pipe_cur_idx];
    if (cur_out_off) *cur_out_off = g_pipe_cur_off[1 - g_pipe_cur_idx];
    if (norm_ptr) *norm_ptr = bb ? (float *)(bb + g_pipe_norm_off) : NULL;
    if (moe_ptr) *moe_ptr = bb ? (float *)(bb + g_pipe_moe_off) : NULL;
}

void metal_core_pipe_flip_cur(void) {
    g_pipe_cur_idx = 1 - g_pipe_cur_idx;
}

void metal_core_encode_post_moe_ext(void *enc_ptr, const GPUCoreConfig *cfg, void *mlp_conv_w, void *mlp_conv_hist, int n_tok, void *buf_ptr, size_t cur_in_off, size_t moe_off, size_t cur_out_off) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_ptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    int hidden = cfg->hidden;
    enc_sconv_batch(enc, buf, moe_off, hidden,
                    mlp_conv_w, g_dummy_buf, 0, 0, 0,
                    mlp_conv_hist, buf, cur_out_off,
                    buf, cur_in_off, 1, hidden,
                    hidden, cfg->sconv_k, 1, 0, n_tok);
}

int metal_core_pipe_post_moe(const GPUCoreConfig *cfg, void *mlp_conv_w, void *mlp_conv_hist, int n_tok) {
    g_batch_fail = 0;
    if (!g_core_ready || !g_batch_buf || !cfg || !mlp_conv_w || !mlp_conv_hist || n_tok <= 0 || n_tok > 1024) {
        g_batch_fail = 8;
        return 0;
    }
    size_t cur_in = g_pipe_cur_off[g_pipe_cur_idx];
    size_t cur_out = g_pipe_cur_off[1 - g_pipe_cur_idx];
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        metal_core_encode_post_moe_ext((__bridge void *)enc, cfg, mlp_conv_w, mlp_conv_hist, n_tok,
                                       (__bridge void *)g_batch_buf, cur_in, g_pipe_moe_off, cur_out);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            g_batch_fail = 9;
            return 0;
        }
    }
    g_pipe_cur_idx = 1 - g_pipe_cur_idx;
    return 1;
}

typedef struct {
    const GPUCoreConfig *cfg;
    void *mlp_conv_w;
    void *mlp_conv_hist;
    int n_tok;
    size_t cur_in;
    size_t cur_out;
} PipePostCtx;

static void pipe_post_cb(void *enc_ptr, void *ctx_ptr) {
    PipePostCtx *c = (PipePostCtx *)ctx_ptr;
    metal_core_encode_post_moe_ext(enc_ptr, c->cfg, c->mlp_conv_w, c->mlp_conv_hist, c->n_tok,
                                   (__bridge void *)g_batch_buf, c->cur_in, g_pipe_moe_off, c->cur_out);
}

int metal_core_pipe_run_moe_post(const GPUCoreConfig *cfg,
                                 void *mlp_conv_w,
                                 void *mlp_conv_hist,
                                 const MetalGGUFExpert *experts,
                                 int n_exp,
                                 int n_tok,
                                 const int *tok_pos,
                                 const float *tok_wt) {
    if (!g_core_ready || !g_batch_buf || !cfg || !mlp_conv_w || !mlp_conv_hist || n_tok <= 0 || n_tok > 1024) return 0;
    PipePostCtx ctx = {
        cfg, mlp_conv_w, mlp_conv_hist, n_tok,
        g_pipe_cur_off[g_pipe_cur_idx], g_pipe_cur_off[1 - g_pipe_cur_idx]
    };
    if (!metal_run_moe_gguf_pipe(experts, n_exp, (__bridge void *)g_batch_buf,
                                 g_pipe_norm_off, g_pipe_moe_off,
                                 n_tok, cfg->hidden, cfg->inter, cfg->gate_beta, cfg->up_beta,
                                 tok_pos, tok_wt, cfg->active_experts,
                                 pipe_post_cb, &ctx)) {
        return 0;
    }
    g_pipe_cur_idx = 1 - g_pipe_cur_idx;
    return 1;
}

static int metal_core_pre_moe_ex(const GPUCoreConfig *cfg,
                                 const GPUCoreLayer *layer,
                                 const GPUCoreSlot *slot,
                                 void **expert_res_handles,
                                 int n_expert_res,
                                 int n_tok,
                                 int pos0,
                                 const float *taus,
                                 int pipe_mode,
                                 int pipe_has_msg,
                                 id<MTLComputeCommandEncoder> ext_enc,
                                 float *curs,
                                 float *blocks,
                                 int *n_blocks,
                                 const float *banks,
                                 int n_bank,
                                 const float *bank_out,
                                 float *normed,
                                 int *ids,
                                 float *weights) {
    g_batch_fail = 0;
    if (!g_core_ready || !g_ws_buf || !cfg || !layer || !slot || n_tok <= 0 || n_tok > 1024 ||
        !taus || (!ext_enc && (!ids || !weights)) || (!pipe_mode && (!curs || !blocks || !n_blocks || !normed))) {
        g_batch_fail = 1;
        return 0;
    }
    const GPUCoreLayer *L = layer;
    const GPUCoreSlot *S = slot;
    if (!S->k_conv_hist || !S->v_conv_hist || !S->attn_conv_hist || !S->kv_k_buf || !S->kv_v_buf) {
        g_batch_fail = 2;
        return 0;
    }
    int hidden = cfg->hidden;
    int heads = cfg->heads;
    int kv_heads = cfg->kv_heads;
    int head_dim = cfg->head_dim;
    int q_dim = heads * head_dim;
    int kv_dim = kv_heads * head_dim;
    int r_dim = heads * cfg->d_rel;
    int k_act = cfg->active_experts;
    int inter = cfg->inter;
    int n_blocks0 = pipe_mode ? g_pipe_n_blocks : *n_blocks;
    int n_blocks_out = n_blocks0 + ((L->phys % cfg->attn_res_block_size == 0) ? 1 : 0);
    if (n_blocks0 < 0 || n_blocks_out > 16 || k_act <= 0 || k_act > 16) {
        g_batch_fail = 3;
        return 0;
    }
    int has_msg = pipe_mode ? pipe_has_msg : (bank_out != NULL);
    if (pipe_mode) {
        n_bank = g_pipe_n_bank - 1;
    }
    if (has_msg && (n_bank < 0 || n_bank + 1 > 16 || (!pipe_mode && n_bank > 0 && banks == NULL))) {
        g_batch_fail = 4;
        return 0;
    }
    size_t hidden_b = (size_t)hidden * sizeof(float);
    size_t cur_bytes = (size_t)n_tok * hidden_b;
    size_t blk_bytes = (size_t)n_tok * 16 * hidden_b;
    size_t id_bytes = (size_t)n_tok * (size_t)k_act * sizeof(int);
    size_t wt_bytes = (size_t)n_tok * (size_t)k_act * sizeof(float);
    size_t boff = 0;
    size_t in_cur, in_blk, in_bank, out_cur, out_blk, out_norm, out_ids, out_wts;
    if (pipe_mode) {
        in_cur = g_pipe_cur_off[g_pipe_cur_idx];
        out_cur = g_pipe_cur_off[1 - g_pipe_cur_idx];
        in_blk = g_pipe_blk_off;
        out_blk = g_pipe_blk_off;
        in_bank = g_pipe_bank_off;
        out_norm = g_pipe_norm_off;
        out_ids = g_pipe_ids_off;
        out_wts = g_pipe_wts_off;
        boff = g_pipe_scratch_off;
    } else {
        in_cur = boff; boff = align256c(boff + cur_bytes);
        in_blk = boff; boff = align256c(boff + blk_bytes);
        in_bank = boff; boff = align256c(boff + blk_bytes);
        out_cur = boff; boff = align256c(boff + cur_bytes);
        out_blk = boff; boff = align256c(boff + blk_bytes);
        out_norm = boff; boff = align256c(boff + cur_bytes);
        out_ids = boff; boff = align256c(boff + id_bytes);
        out_wts = boff; boff = align256c(boff + wt_bytes);
    }
    int q_rows = L->q_packed.rows, k_rows = L->k_packed.rows, v_rows = L->v_packed.rows;
    int q_cols = L->q_packed.cols, k_cols = L->k_packed.cols, v_cols = L->v_packed.cols;
    int wo_rows = L->wo.rows, wo_cols = L->wo.cols;
    int q_gemm = L->q_packed.kind == 4 && L->k_packed.kind == 4 && L->v_packed.kind == 4 &&
                 q_cols == hidden && k_cols == hidden && v_cols == hidden &&
                 q_cols > 0 && q_cols <= 3072 && (q_cols % 32) == 0 &&
                 (k_cols % 32) == 0 && (v_cols % 32) == 0;
    int wo_gemm = q_gemm && L->wo.kind == 4 && wo_cols > 0 && wo_cols <= 3072 && (wo_cols % 32) == 0;
    size_t gemm_q_in = 0, gemm_k_in = 0, gemm_v_in = 0;
    size_t gemm_q_out = 0, gemm_k_out = 0, gemm_v_out = 0, gemm_a = 0, gemm_wo = 0;
    size_t gemm_pq = 0, gemm_pg = 0, gemm_pr = 0, gemm_ps = 0;
    size_t ctrl_q = 0, ctrl_k = 0, ctrl_v = 0, ctrl_mq = 0, ctrl_mk = 0, ctrl_mv = 0;
    size_t ctrl_ra = 0, ctrl_rb = 0, ctrl_gate = 0, ctrl_cat = 0;
    int ctrl_f32 = L->ctrl_down[0].kind == 0 && L->ctrl_gain[0].kind == 0 && L->ctrl_forget[0].kind == 0 && g_cp_loop_f32 != nil;
    int ctrl_bf16 = L->ctrl_down[0].kind == 1 && L->ctrl_gain[0].kind == 1 && L->ctrl_forget[0].kind == 1 && g_cp_loop_up_batch != nil && g_cp_pack != nil;
    int ctrl_batch = has_msg && q_gemm && (ctrl_f32 || ctrl_bf16) &&
                     L->ctrl_down[0].cols == 2 * hidden &&
                     L->ctrl_down[0].rows > 0 && L->ctrl_down[0].rows <= 64 &&
                     L->ctrl_gain[0].rows == hidden && L->ctrl_gain[0].cols == L->ctrl_down[0].rows;
    if (q_gemm) {
        gemm_q_in = boff; boff = align256c(boff + (size_t)n_tok * hidden_b);
        gemm_k_in = boff; boff = align256c(boff + (size_t)n_tok * hidden_b);
        gemm_v_in = boff; boff = align256c(boff + (size_t)n_tok * hidden_b);
        if (ctrl_batch) {
            ctrl_q = boff; boff = align256c(boff + cur_bytes);
            ctrl_k = boff; boff = align256c(boff + cur_bytes);
            ctrl_v = boff; boff = align256c(boff + cur_bytes);
            ctrl_mq = boff; boff = align256c(boff + cur_bytes);
            ctrl_mk = boff; boff = align256c(boff + cur_bytes);
            ctrl_mv = boff; boff = align256c(boff + cur_bytes);
            ctrl_ra = boff; boff = align256c(boff + cur_bytes);
            ctrl_rb = boff; boff = align256c(boff + cur_bytes);
            ctrl_gate = boff; boff = align256c(boff + (size_t)n_tok * 256 * sizeof(float));
            if (ctrl_bf16) {
                ctrl_cat = boff; boff = align256c(boff + (size_t)n_tok * (size_t)(2 * hidden) * sizeof(float));
            }
        }
        gemm_q_out = boff; boff = align256c(boff + (size_t)n_tok * (size_t)q_rows * sizeof(float));
        gemm_k_out = boff; boff = align256c(boff + (size_t)n_tok * (size_t)k_rows * sizeof(float));
        gemm_v_out = boff; boff = align256c(boff + (size_t)n_tok * (size_t)v_rows * sizeof(float));
        if (wo_gemm) {
            int attn_dim = wo_cols > q_dim ? wo_cols : q_dim;
            gemm_a = boff; boff = align256c(boff + (size_t)n_tok * (size_t)attn_dim * sizeof(float));
            gemm_wo = boff; boff = align256c(boff + (size_t)n_tok * (size_t)wo_rows * sizeof(float));
            gemm_pq = boff; boff = align256c(boff + (size_t)n_tok * (size_t)q_dim * sizeof(float));
            gemm_pg = boff; boff = align256c(boff + (size_t)n_tok * (size_t)q_dim * sizeof(float));
            gemm_pr = boff; boff = align256c(boff + (size_t)n_tok * (size_t)r_dim * sizeof(float));
            gemm_ps = boff; boff = align256c(boff + (size_t)n_tok * (size_t)heads * sizeof(float));
        }
    }
    if (!ensure_batch_buf(boff)) {
        g_batch_fail = 5;
        return 0;
    }
    uint8_t *bb = (uint8_t *)[g_batch_buf contents];
    if (!pipe_mode) {
        memcpy(bb + in_cur, curs, cur_bytes);
        if (n_blocks0 > 0) {
            for (int tok = 0; tok < n_tok; tok++) {
                size_t bo = (size_t)tok * 16 * hidden_b;
                memcpy(bb + in_blk + bo, (const uint8_t *)blocks + bo, (size_t)n_blocks0 * hidden_b);
            }
        }
        if (has_msg) {
            for (int tok = 0; tok < n_tok; tok++) {
                uint8_t *dst = bb + in_bank + (size_t)tok * 16 * hidden_b;
                if (n_bank > 0) {
                    memcpy(dst, (const uint8_t *)banks + (size_t)tok * 16 * hidden_b, (size_t)n_bank * hidden_b);
                }
                memcpy(dst + (size_t)n_bank * hidden_b,
                       (const uint8_t *)bank_out + (size_t)tok * hidden_b, hidden_b);
            }
        }
    }

    size_t off = 0;
    size_t blocks_off     = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t bank_off       = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t normed_st_off  = off; off = align256c(off + (size_t)16 * hidden_b);
    size_t cur_off        = off; off = align256c(off + hidden_b);
    size_t msgs_off       = off; off = align256c(off + (size_t)4 * hidden_b);
    size_t in_qkv_off     = off; off = align256c(off + (size_t)3 * hidden_b);
    size_t norm_qkv_off   = off; off = align256c(off + (size_t)3 * hidden_b);
    size_t ffn_in_off     = off; off = align256c(off + hidden_b);
    size_t normed_mlp_off = off; off = align256c(off + hidden_b);
    size_t gate_in_off    = off; off = align256c(off + (size_t)2 * hidden_b);
    size_t ctrl_gate_off  = off; off = align256c(off + (size_t)512 * sizeof(float));
    size_t ctrl_gain_off  = off; off = align256c(off + hidden_b);
    size_t ctrl_forg_off  = off; off = align256c(off + hidden_b);
    size_t q_pack_off     = off; off = align256c(off + (size_t)(2 * q_dim + 2 * kv_dim + r_dim + heads + 64) * sizeof(float));
    size_t k_pack_off     = off; off = align256c(off + (size_t)(kv_dim + kv_heads * cfg->sconv_k + 64) * sizeof(float));
    size_t v_pack_off     = off; off = align256c(off + (size_t)(kv_dim + kv_heads * cfg->sconv_k + 64) * sizeof(float));
    size_t k_conv_off     = off; off = align256c(off + (size_t)kv_dim * sizeof(float));
    size_t v_conv_off     = off; off = align256c(off + (size_t)kv_dim * sizeof(float));
    size_t attn_out_off   = off; off = align256c(off + (size_t)q_dim * sizeof(float));
    size_t split_scr_off  = off; off = align256c(off + (size_t)heads * 32 * (2 + head_dim) * sizeof(float));
    size_t wo_out_off     = off; off = align256c(off + hidden_b);
    size_t router_off     = off; off = align256c(off + (size_t)cfg->experts * sizeof(float));
    if (off > [g_ws_buf length]) {
        g_batch_fail = 6;
        return 0;
    }

    id<MTLComputePipelineState> p_bf16_attn = metal_get_attn_pso();
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = ext_enc;
    if (enc == nil) {
        cmd = [metal_get_queue() commandBuffer];
        enc = [cmd computeCommandEncoder];
    }
    {
        (void)expert_res_handles;
        (void)n_expert_res;
        id<MTLBuffer> kb = (__bridge id<MTLBuffer>)S->kv_k_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)S->kv_v_buf;
        id<MTLBuffer> rpb = L->rel_proj_buf ? (__bridge id<MTLBuffer>)L->rel_proj_buf : g_dummy_buf;
        id<MTLBuffer> rbb = L->router_bias_buf ? (__bridge id<MTLBuffer>)L->router_bias_buf : g_dummy_buf;
        float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);
        if (!q_gemm) {
        for (int tok = 0; tok < n_tok; tok++) {
            int pos = pos0 + tok;
            float tau = taus[tok];
            int n_blocks = n_blocks0;
            enc_copy(enc, g_batch_buf, in_cur + (size_t)tok * hidden_b, g_ws_buf, cur_off, hidden);
            if (n_blocks0 > 0) {
                enc_copy(enc, g_batch_buf, in_blk + (size_t)tok * 16 * hidden_b, g_ws_buf, blocks_off, n_blocks0 * hidden);
            }
            if (has_msg) {
                enc_copy(enc, g_batch_buf, in_bank + (size_t)tok * 16 * hidden_b, g_ws_buf, bank_off, (n_bank + 1) * hidden);
                enc_attn_res(enc, g_ws_buf, bank_off, n_bank + 1,
                             normed_st_off, L->msg_q_buf, 4, msgs_off, hidden, cfg->norm_eps);
            }
            size_t inQ_off = cur_off, inK_off = cur_off, inV_off = cur_off;
            if (L->attn_res_q_buf != NULL) {
                enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                                 normed_st_off, L->attn_res_q_buf, L->attn_res_nq,
                                 in_qkv_off, hidden, cfg->norm_eps);
                inQ_off = in_qkv_off;
                if (L->is_swa) {
                    inK_off = in_qkv_off;
                    inV_off = in_qkv_off;
                } else {
                    inK_off = in_qkv_off + hidden_b;
                    inV_off = in_qkv_off + 2 * hidden_b;
                }
            }
            if (has_msg) {
                enc_loop_ctrl(enc, g_ws_buf, inQ_off, msgs_off, norm_qkv_off,
                              gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                              &L->ctrl_down[0], &L->ctrl_gain[0], &L->ctrl_forget[0], hidden, cfg->norm_eps);
                enc_loop_ctrl(enc, g_ws_buf, inK_off, msgs_off + hidden_b, norm_qkv_off + hidden_b,
                              gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                              &L->ctrl_down[1], &L->ctrl_gain[1], &L->ctrl_forget[1], hidden, cfg->norm_eps);
                enc_loop_ctrl(enc, g_ws_buf, inV_off, msgs_off + 2 * hidden_b, norm_qkv_off + 2 * hidden_b,
                              gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                              &L->ctrl_down[2], &L->ctrl_gain[2], &L->ctrl_forget[2], hidden, cfg->norm_eps);
                inQ_off = norm_qkv_off;
                inK_off = norm_qkv_off + hidden_b;
                inV_off = norm_qkv_off + 2 * hidden_b;
            }
            size_t qkv_norm_dst = has_msg ? in_qkv_off : norm_qkv_off;
            size_t q_off, gate_off, k_off, v_off, r_off, sink_off;
            size_t k_dyn_off = 0, v_dyn_off = 0;
            int has_dyn = 0;
            if (L->is_swa) {
                if (!has_msg) {
                    enc_rms(enc, g_ws_buf, inQ_off, L->norm_buf, g_ws_buf, qkv_norm_dst, 1, hidden, cfg->norm_eps);
                    metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst, g_ws_buf, q_pack_off,
                                            L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
                    metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst, g_ws_buf, k_pack_off,
                                            L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
                    metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst, g_ws_buf, v_pack_off,
                                            L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
                } else {
                    enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                             L->norm_buf, NULL, NULL, 1, qkv_norm_dst, hidden, cfg->norm_eps);
                    metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst, g_ws_buf, q_pack_off,
                                            L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
                    metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst + hidden_b, g_ws_buf, k_pack_off,
                                            L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
                    metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                            g_ws_buf, qkv_norm_dst + 2 * hidden_b, g_ws_buf, v_pack_off,
                                            L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
                }
                q_off = q_pack_off;
                gate_off = q_pack_off + (size_t)q_dim * sizeof(float);
                r_off = gate_off + (size_t)q_dim * sizeof(float);
                sink_off = r_off + (size_t)r_dim * sizeof(float);
                k_off = k_pack_off;
                v_off = v_pack_off;
            } else {
                has_dyn = 1;
                enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                         L->q_norm_buf, L->k_norm_buf, L->v_norm_buf, 0, qkv_norm_dst, hidden, cfg->norm_eps);
                metal_encode_matvec_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                        g_ws_buf, qkv_norm_dst, g_ws_buf, q_pack_off,
                                        L->q_packed.rows, L->q_packed.cols, L->q_packed.kind, L->q_packed.global_scale);
                metal_encode_matvec_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                        g_ws_buf, qkv_norm_dst + hidden_b, g_ws_buf, k_pack_off,
                                        L->k_packed.rows, L->k_packed.cols, L->k_packed.kind, L->k_packed.global_scale);
                metal_encode_matvec_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                        g_ws_buf, qkv_norm_dst + 2 * hidden_b, g_ws_buf, v_pack_off,
                                        L->v_packed.rows, L->v_packed.cols, L->v_packed.kind, L->v_packed.global_scale);
                q_off = q_pack_off;
                gate_off = q_pack_off + (size_t)q_dim * sizeof(float);
                r_off = gate_off + (size_t)q_dim * sizeof(float);
                sink_off = r_off + (size_t)r_dim * sizeof(float);
                k_off = k_pack_off;
                k_dyn_off = k_pack_off + (size_t)kv_dim * sizeof(float);
                v_off = v_pack_off;
                v_dyn_off = v_pack_off + (size_t)kv_dim * sizeof(float);
            }
            enc_sconv(enc, g_ws_buf, k_off, L->k_conv_w_buf, g_ws_buf, k_dyn_off, has_dyn,
                      S->k_conv_hist, g_ws_buf, k_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);
            enc_sconv(enc, g_ws_buf, v_off, L->v_conv_w_buf, g_ws_buf, v_dyn_off, has_dyn,
                      S->v_conv_hist, g_ws_buf, v_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);
            float mul_tau = (!L->is_swa) ? tau : 1.0f;
            enc_l2clip(enc, g_ws_buf, q_off, L->q_clip_buf, heads, head_dim, cfg->qk_l2_clip, mul_tau);
            enc_l2clip(enc, g_ws_buf, k_conv_off, NULL, kv_heads, head_dim, cfg->qk_l2_clip, 1.0f);
            enc_rms(enc, g_ws_buf, v_conv_off, NULL, g_ws_buf, v_conv_off, kv_heads, head_dim, cfg->norm_eps);
            enc_l2clip(enc, g_ws_buf, r_off, L->rel_clip_buf, heads, cfg->d_rel, cfg->rel_l2_clip, mul_tau);
            int start_pos = 0;
            if (L->is_swa && pos + 1 > cfg->window) start_pos = pos + 1 - cfg->window;
            if (S->is_q4) {
                HostKVQ4Params qp = {kv_dim, pos * S->kv_q4_bytes};
                [enc setComputePipelineState:g_cp_kv_q4];
                [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
                [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
                [enc setBuffer:kb offset:0 atIndex:2];
                [enc setBuffer:vb offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(kv_dim / 32), 2, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                encode_q4_attn(enc, q_off, r_off, sink_off, gate_off, rpb, kb, vb,
                               attn_out_off, split_scr_off,
                               heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                               pos, start_pos, inv_sqrt_d);
            } else {
                int slot_idx = L->is_swa ? (pos % cfg->window) : pos;
                HostKVBF16Params bp = {kv_dim, slot_idx * kv_dim};
                [enc setComputePipelineState:g_cp_kv_bf16];
                [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
                [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
                [enc setBuffer:kb offset:0 atIndex:2];
                [enc setBuffer:vb offset:0 atIndex:3];
                [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kv_dim + 127) / 128), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                HostBF16AttnParams ap = {heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                         L->is_swa, cfg->window, pos, start_pos, inv_sqrt_d};
                [enc setComputePipelineState:p_bf16_attn];
                [enc setBuffer:g_ws_buf offset:q_off atIndex:0];
                [enc setBuffer:g_ws_buf offset:r_off atIndex:1];
                [enc setBuffer:g_ws_buf offset:sink_off atIndex:2];
                [enc setBuffer:g_ws_buf offset:gate_off atIndex:3];
                [enc setBuffer:rpb offset:0 atIndex:4];
                [enc setBuffer:kb offset:0 atIndex:5];
                [enc setBuffer:vb offset:0 atIndex:6];
                [enc setBuffer:g_ws_buf offset:attn_out_off atIndex:7];
                [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            metal_encode_matvec_ext(enc, L->wo.raw_buf, L->wo.scale_buf,
                                    g_ws_buf, attn_out_off, g_ws_buf, wo_out_off,
                                    L->wo.rows, L->wo.cols, L->wo.kind, L->wo.global_scale);
            if (L->phys % cfg->attn_res_block_size == 0) {
                enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, blocks_off + (size_t)n_blocks * hidden_b, hidden);
                n_blocks++;
                enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                              S->attn_conv_hist, g_ws_buf, cur_off, g_dummy_buf, 0, 0, hidden, cfg->sconv_k, 1, 0);
            } else {
                enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                              S->attn_conv_hist, g_ws_buf, cur_off, g_ws_buf, cur_off, 1, hidden, cfg->sconv_k, 1, 0);
            }
            enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                             normed_st_off, L->mlp_res_q_buf, 1, ffn_in_off, hidden, cfg->norm_eps);
            size_t mlp_in_off = ffn_in_off;
            if (has_msg) {
                enc_copy(enc, g_batch_buf, in_bank + (size_t)tok * 16 * hidden_b, g_ws_buf, bank_off, (n_bank + 1) * hidden);
                enc_attn_res(enc, g_ws_buf, bank_off, n_bank + 1,
                             normed_st_off, L->msg_q_buf, 4, msgs_off, hidden, cfg->norm_eps);
                enc_loop_ctrl(enc, g_ws_buf, ffn_in_off, msgs_off + 3 * hidden_b, norm_qkv_off,
                              gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                              &L->ctrl_down[3], &L->ctrl_gain[3], &L->ctrl_forget[3], hidden, cfg->norm_eps);
                mlp_in_off = norm_qkv_off;
            }
            enc_rms(enc, g_ws_buf, mlp_in_off, L->mlp_norm_buf, g_ws_buf, normed_mlp_off, 1, hidden, cfg->norm_eps);
            metal_encode_matvec_ext(enc, L->router.raw_buf, L->router.scale_buf,
                                    g_ws_buf, normed_mlp_off, g_ws_buf, router_off,
                                    L->router.rows, L->router.cols, L->router.kind, L->router.global_scale);
            HostRouteParams rtp = {cfg->experts, k_act, L->router_bias_buf != NULL ? 1 : 0, cfg->route_scale};
            [enc setComputePipelineState:g_cp_route];
            [enc setBuffer:g_ws_buf offset:router_off atIndex:0];
            [enc setBuffer:rbb offset:0 atIndex:1];
            [enc setBuffer:g_batch_buf offset:out_ids + (size_t)tok * (size_t)k_act * sizeof(int) atIndex:2];
            [enc setBuffer:g_batch_buf offset:out_wts + (size_t)tok * (size_t)k_act * sizeof(float) atIndex:3];
            [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            enc_copy(enc, g_ws_buf, cur_off, g_batch_buf, out_cur + (size_t)tok * hidden_b, hidden);
            if (n_blocks > 0) {
                enc_copy(enc, g_ws_buf, blocks_off, g_batch_buf, out_blk + (size_t)tok * 16 * hidden_b, n_blocks * hidden);
            }
            enc_copy(enc, g_ws_buf, normed_mlp_off, g_batch_buf, out_norm + (size_t)tok * hidden_b, hidden);
        }
        } else {
            int shared_in = (L->is_swa && !has_msg) ? 1 : 0;
            if (!has_msg && g_cp_mlp_res) {
                if (L->attn_res_q_buf != NULL) {
                    int nq = L->attn_res_nq > 0 ? L->attn_res_nq : 1;
                    if (nq > 3) nq = 3;
                    size_t dests[3] = {gemm_q_in, gemm_k_in, gemm_v_in};
                    void *norms[3] = {
                        L->is_swa ? L->norm_buf : L->q_norm_buf,
                        L->is_swa ? L->norm_buf : L->k_norm_buf,
                        L->is_swa ? L->norm_buf : L->v_norm_buf};
                    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)L->attn_res_q_buf;
                    HostMLPResBatchParams mp = {n_blocks0, hidden, cfg->norm_eps, 1.0f / sqrtf((float)hidden), 16};
                    for (int qi = 0; qi < nq; qi++) {
                        [enc setComputePipelineState:g_cp_mlp_res];
                        [enc setBuffer:g_batch_buf offset:in_blk atIndex:0];
                        [enc setBuffer:g_batch_buf offset:in_cur atIndex:1];
                        [enc setBuffer:qb offset:(size_t)qi * hidden_b atIndex:2];
                        [enc setBuffer:g_batch_buf offset:dests[qi] atIndex:3];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        enc_rms(enc, g_batch_buf, dests[qi], norms[qi], g_batch_buf, dests[qi], n_tok, hidden, cfg->norm_eps);
                    }
                } else if (L->is_swa) {
                    enc_rms(enc, g_batch_buf, in_cur, L->norm_buf, g_batch_buf, gemm_q_in, n_tok, hidden, cfg->norm_eps);
                } else {
                    enc_rms(enc, g_batch_buf, in_cur, L->q_norm_buf, g_batch_buf, gemm_q_in, n_tok, hidden, cfg->norm_eps);
                    enc_rms(enc, g_batch_buf, in_cur, L->k_norm_buf, g_batch_buf, gemm_k_in, n_tok, hidden, cfg->norm_eps);
                    enc_rms(enc, g_batch_buf, in_cur, L->v_norm_buf, g_batch_buf, gemm_v_in, n_tok, hidden, cfg->norm_eps);
                }
            } else if (has_msg && ctrl_batch && g_cp_mlp_res && g_cp_bank_msg && L->msg_q_buf && L->attn_res_q_buf &&
                       (L->ctrl_down[3].kind == 0 || L->ctrl_down[3].kind == 1) && L->ctrl_down[3].cols == 2 * hidden &&
                       L->ctrl_gain[3].kind == L->ctrl_down[3].kind && L->ctrl_forget[3].kind == L->ctrl_down[3].kind) {
                int nq = L->attn_res_nq > 0 ? L->attn_res_nq : 1;
                if (nq > 3) nq = 3;
                size_t dests[3] = {ctrl_q, ctrl_k, ctrl_v};
                id<MTLBuffer> qb = (__bridge id<MTLBuffer>)L->attn_res_q_buf;
                HostMLPResBatchParams mp = {n_blocks0, hidden, cfg->norm_eps, 1.0f / sqrtf((float)hidden), 16};
                int ncompute = L->is_swa ? 1 : nq;
                for (int qi = 0; qi < ncompute; qi++) {
                    [enc setComputePipelineState:g_cp_mlp_res];
                    [enc setBuffer:g_batch_buf offset:in_blk atIndex:0];
                    [enc setBuffer:g_batch_buf offset:in_cur atIndex:1];
                    [enc setBuffer:qb offset:(size_t)qi * hidden_b atIndex:2];
                    [enc setBuffer:g_batch_buf offset:dests[qi] atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (L->is_swa) {
                    enc_copy(enc, g_batch_buf, ctrl_q, g_batch_buf, ctrl_k, n_tok * hidden);
                    enc_copy(enc, g_batch_buf, ctrl_q, g_batch_buf, ctrl_v, n_tok * hidden);
                }
                id<MTLBuffer> mq = (__bridge id<MTLBuffer>)L->msg_q_buf;
                size_t mdst[3] = {ctrl_mq, ctrl_mk, ctrl_mv};
                for (int qi = 0; qi < 3; qi++) {
                    struct { int n_states; int dim; float eps; float scale; int bank_stride; } bp =
                        {n_bank + 1, hidden, cfg->norm_eps, 1.0f / sqrtf((float)hidden), 16};
                    [enc setComputePipelineState:g_cp_bank_msg];
                    [enc setBuffer:g_batch_buf offset:in_bank atIndex:0];
                    [enc setBuffer:mq offset:(size_t)qi * hidden_b atIndex:1];
                    [enc setBuffer:g_batch_buf offset:mdst[qi] atIndex:2];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
            for (int tok = 0; tok < n_tok; tok++) {
                int n_blocks = n_blocks0;
                enc_copy(enc, g_batch_buf, in_cur + (size_t)tok * hidden_b, g_ws_buf, cur_off, hidden);
                if (n_blocks0 > 0) {
                    enc_copy(enc, g_batch_buf, in_blk + (size_t)tok * 16 * hidden_b, g_ws_buf, blocks_off, n_blocks0 * hidden);
                }
                if (has_msg) {
                    enc_copy(enc, g_batch_buf, in_bank + (size_t)tok * 16 * hidden_b, g_ws_buf, bank_off, (n_bank + 1) * hidden);
                    enc_attn_res(enc, g_ws_buf, bank_off, n_bank + 1,
                                 normed_st_off, L->msg_q_buf, 4, msgs_off, hidden, cfg->norm_eps);
                }
                size_t inQ_off = cur_off, inK_off = cur_off, inV_off = cur_off;
                if (L->attn_res_q_buf != NULL) {
                    enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                                     normed_st_off, L->attn_res_q_buf, L->attn_res_nq,
                                     in_qkv_off, hidden, cfg->norm_eps);
                    inQ_off = in_qkv_off;
                    if (L->is_swa) {
                        inK_off = in_qkv_off;
                        inV_off = in_qkv_off;
                    } else {
                        inK_off = in_qkv_off + hidden_b;
                        inV_off = in_qkv_off + 2 * hidden_b;
                    }
                }
                if (has_msg && !ctrl_batch) {
                    enc_loop_ctrl(enc, g_ws_buf, inQ_off, msgs_off, norm_qkv_off,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[0], &L->ctrl_gain[0], &L->ctrl_forget[0], hidden, cfg->norm_eps);
                    enc_loop_ctrl(enc, g_ws_buf, inK_off, msgs_off + hidden_b, norm_qkv_off + hidden_b,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[1], &L->ctrl_gain[1], &L->ctrl_forget[1], hidden, cfg->norm_eps);
                    enc_loop_ctrl(enc, g_ws_buf, inV_off, msgs_off + 2 * hidden_b, norm_qkv_off + 2 * hidden_b,
                                  gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                  &L->ctrl_down[2], &L->ctrl_gain[2], &L->ctrl_forget[2], hidden, cfg->norm_eps);
                    inQ_off = norm_qkv_off;
                    inK_off = norm_qkv_off + hidden_b;
                    inV_off = norm_qkv_off + 2 * hidden_b;
                }
                if (ctrl_batch) {
                    enc_copy(enc, g_ws_buf, inQ_off, g_batch_buf, ctrl_q + (size_t)tok * hidden_b, hidden);
                    enc_copy(enc, g_ws_buf, inK_off, g_batch_buf, ctrl_k + (size_t)tok * hidden_b, hidden);
                    enc_copy(enc, g_ws_buf, inV_off, g_batch_buf, ctrl_v + (size_t)tok * hidden_b, hidden);
                    enc_copy(enc, g_ws_buf, msgs_off, g_batch_buf, ctrl_mq + (size_t)tok * hidden_b, hidden);
                    enc_copy(enc, g_ws_buf, msgs_off + hidden_b, g_batch_buf, ctrl_mk + (size_t)tok * hidden_b, hidden);
                    enc_copy(enc, g_ws_buf, msgs_off + 2 * hidden_b, g_batch_buf, ctrl_mv + (size_t)tok * hidden_b, hidden);
                } else {
                size_t qkv_norm_dst = has_msg ? in_qkv_off : norm_qkv_off;
                if (L->is_swa) {
                    if (!has_msg) {
                        enc_rms(enc, g_ws_buf, inQ_off, L->norm_buf, g_ws_buf, qkv_norm_dst, 1, hidden, cfg->norm_eps);
                    } else {
                        enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                                 L->norm_buf, NULL, NULL, 1, qkv_norm_dst, hidden, cfg->norm_eps);
                    }
                } else {
                    enc_rms3(enc, g_ws_buf, inQ_off, inK_off, inV_off,
                             L->q_norm_buf, L->k_norm_buf, L->v_norm_buf, 0, qkv_norm_dst, hidden, cfg->norm_eps);
                }
                enc_copy(enc, g_ws_buf, qkv_norm_dst, g_batch_buf, gemm_q_in + (size_t)tok * hidden_b, hidden);
                if (!shared_in) {
                    enc_copy(enc, g_ws_buf, qkv_norm_dst + hidden_b, g_batch_buf, gemm_k_in + (size_t)tok * hidden_b, hidden);
                    enc_copy(enc, g_ws_buf, qkv_norm_dst + 2 * hidden_b, g_batch_buf, gemm_v_in + (size_t)tok * hidden_b, hidden);
                }
                }
            }
            }
            if (ctrl_batch) {
                const GPUMatRef *cd[3] = {&L->ctrl_down[0], &L->ctrl_down[1], &L->ctrl_down[2]};
                const GPUMatRef *cg[3] = {&L->ctrl_gain[0], &L->ctrl_gain[1], &L->ctrl_gain[2]};
                const GPUMatRef *cf[3] = {&L->ctrl_forget[0], &L->ctrl_forget[1], &L->ctrl_forget[2]};
                size_t cin[3] = {ctrl_q, ctrl_k, ctrl_v};
                size_t cm[3] = {ctrl_mq, ctrl_mk, ctrl_mv};
                size_t cout[3] = {gemm_q_in, gemm_k_in, gemm_v_in};
                void *nw[3] = {L->is_swa ? L->norm_buf : L->q_norm_buf,
                               L->is_swa ? L->norm_buf : L->k_norm_buf,
                               L->is_swa ? L->norm_buf : L->v_norm_buf};
                for (int s = 0; s < 3; s++) {
                    if (ctrl_bf16) {
                        enc_loop_ctrl_bf16_batch(enc, g_batch_buf, cin[s], g_batch_buf, cm[s], g_batch_buf, cout[s],
                                                 g_batch_buf, ctrl_ra, g_batch_buf, ctrl_rb, g_batch_buf, ctrl_gate,
                                                 g_batch_buf, ctrl_cat, cd[s], cg[s], cf[s], n_tok, hidden, cfg->norm_eps);
                    } else {
                        enc_loop_ctrl_f32_batch(enc, g_batch_buf, cin[s], g_batch_buf, cm[s], g_batch_buf, cout[s],
                                                g_batch_buf, ctrl_ra, g_batch_buf, ctrl_rb, g_batch_buf, ctrl_gate,
                                                cd[s], cg[s], cf[s], n_tok, hidden, cfg->norm_eps);
                    }
                    enc_rms(enc, g_batch_buf, cout[s], nw[s], g_batch_buf, cout[s], n_tok, hidden, cfg->norm_eps);
                }
            }
            size_t k_in = shared_in ? gemm_q_in : gemm_k_in;
            size_t v_in = shared_in ? gemm_q_in : gemm_v_in;
            metal_encode_q8_gemm_ext(enc, L->q_packed.raw_buf, L->q_packed.scale_buf,
                                     g_batch_buf, gemm_q_in, g_batch_buf, gemm_q_out, q_rows, q_cols, n_tok);
            metal_encode_q8_gemm_ext(enc, L->k_packed.raw_buf, L->k_packed.scale_buf,
                                     g_batch_buf, k_in, g_batch_buf, gemm_k_out, k_rows, k_cols, n_tok);
            metal_encode_q8_gemm_ext(enc, L->v_packed.raw_buf, L->v_packed.scale_buf,
                                     g_batch_buf, v_in, g_batch_buf, gemm_v_out, v_rows, v_cols, n_tok);

            int prep = g_cp_sconv_batch != nil && g_cp_l2_batch != nil;
            if (prep) {
                int tap = !L->is_swa;
                int dyn = !L->is_swa;
                enc_sconv_batch(enc, g_batch_buf, gemm_k_out, k_rows,
                                L->k_conv_w_buf, dyn ? g_batch_buf : g_dummy_buf,
                                dyn ? gemm_k_out + (size_t)kv_dim * sizeof(float) : 0,
                                dyn, k_rows, S->k_conv_hist, g_batch_buf, gemm_k_in,
                                g_dummy_buf, 0, 0, 0,
                                kv_dim, cfg->sconv_k, kv_heads, tap, n_tok);
                enc_sconv_batch(enc, g_batch_buf, gemm_v_out, v_rows,
                                L->v_conv_w_buf, dyn ? g_batch_buf : g_dummy_buf,
                                dyn ? gemm_v_out + (size_t)kv_dim * sizeof(float) : 0,
                                dyn, v_rows, S->v_conv_hist, g_batch_buf, gemm_v_in,
                                g_dummy_buf, 0, 0, 0,
                                kv_dim, cfg->sconv_k, kv_heads, tap, n_tok);
                int use_tau = !L->is_swa;
                enc_l2_batch(enc, g_batch_buf, gemm_q_out, L->q_clip_buf, taus, n_tok,
                             heads, head_dim, q_rows, cfg->qk_l2_clip, use_tau);
                enc_l2_batch(enc, g_batch_buf, gemm_k_in, NULL, taus, n_tok,
                             kv_heads, head_dim, kv_dim, cfg->qk_l2_clip, 0);
                enc_l2_batch(enc, g_batch_buf, gemm_q_out + (size_t)(2 * q_dim) * sizeof(float),
                             L->rel_clip_buf, taus, n_tok,
                             heads, cfg->d_rel, q_rows, cfg->rel_l2_clip, use_tau);
            }
            int batch_attn = prep && wo_gemm && wo_cols == q_dim && g_cp_pack != nil &&
                             (S->is_q4 ? g_cp_kv_q4_batch != nil : (g_cp_kv_bf16_batch != nil && L->is_swa && cfg->window <= 2048));

            if (!batch_attn) {
            for (int tok = 0; tok < n_tok; tok++) {
                int pos = pos0 + tok;
                float tau = taus[tok];
                int n_blocks = n_blocks0;
                enc_copy(enc, g_batch_buf, in_cur + (size_t)tok * hidden_b, g_ws_buf, cur_off, hidden);
                if (n_blocks0 > 0) {
                    enc_copy(enc, g_batch_buf, in_blk + (size_t)tok * 16 * hidden_b, g_ws_buf, blocks_off, n_blocks0 * hidden);
                }
                enc_copy(enc, g_batch_buf, gemm_q_out + (size_t)tok * (size_t)q_rows * sizeof(float), g_ws_buf, q_pack_off, q_rows);
                enc_copy(enc, g_batch_buf, gemm_k_out + (size_t)tok * (size_t)k_rows * sizeof(float), g_ws_buf, k_pack_off, k_rows);
                enc_copy(enc, g_batch_buf, gemm_v_out + (size_t)tok * (size_t)v_rows * sizeof(float), g_ws_buf, v_pack_off, v_rows);
                size_t q_off = q_pack_off;
                size_t gate_off = q_pack_off + (size_t)q_dim * sizeof(float);
                size_t r_off = gate_off + (size_t)q_dim * sizeof(float);
                size_t sink_off = r_off + (size_t)r_dim * sizeof(float);
                size_t k_off = k_pack_off;
                size_t v_off = v_pack_off;
                size_t k_dyn_off = 0, v_dyn_off = 0;
                int has_dyn = 0;
                if (!L->is_swa) {
                    has_dyn = 1;
                    k_dyn_off = k_pack_off + (size_t)kv_dim * sizeof(float);
                    v_dyn_off = v_pack_off + (size_t)kv_dim * sizeof(float);
                }
                if (prep) {
                    enc_copy(enc, g_batch_buf, gemm_k_in + (size_t)tok * (size_t)kv_dim * sizeof(float), g_ws_buf, k_conv_off, kv_dim);
                    enc_copy(enc, g_batch_buf, gemm_v_in + (size_t)tok * (size_t)kv_dim * sizeof(float), g_ws_buf, v_conv_off, kv_dim);
                } else {
                    enc_sconv(enc, g_ws_buf, k_off, L->k_conv_w_buf, g_ws_buf, k_dyn_off, has_dyn,
                              S->k_conv_hist, g_ws_buf, k_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);
                    enc_sconv(enc, g_ws_buf, v_off, L->v_conv_w_buf, g_ws_buf, v_dyn_off, has_dyn,
                              S->v_conv_hist, g_ws_buf, v_conv_off, kv_dim, cfg->sconv_k, kv_heads, !L->is_swa);
                    float mul_tau = (!L->is_swa) ? tau : 1.0f;
                    enc_l2clip(enc, g_ws_buf, q_off, L->q_clip_buf, heads, head_dim, cfg->qk_l2_clip, mul_tau);
                    enc_l2clip(enc, g_ws_buf, k_conv_off, NULL, kv_heads, head_dim, cfg->qk_l2_clip, 1.0f);
                    enc_l2clip(enc, g_ws_buf, r_off, L->rel_clip_buf, heads, cfg->d_rel, cfg->rel_l2_clip, mul_tau);
                }
                enc_rms(enc, g_ws_buf, v_conv_off, NULL, g_ws_buf, v_conv_off, kv_heads, head_dim, cfg->norm_eps);
                int start_pos = 0;
                if (L->is_swa && pos + 1 > cfg->window) start_pos = pos + 1 - cfg->window;
                if (S->is_q4) {
                    HostKVQ4Params qp = {kv_dim, pos * S->kv_q4_bytes};
                    [enc setComputePipelineState:g_cp_kv_q4];
                    [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
                    [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
                    [enc setBuffer:kb offset:0 atIndex:2];
                    [enc setBuffer:vb offset:0 atIndex:3];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(kv_dim / 32), 2, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    encode_q4_attn(enc, q_off, r_off, sink_off, gate_off, rpb, kb, vb,
                                   attn_out_off, split_scr_off,
                                   heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                   pos, start_pos, inv_sqrt_d);
                } else {
                    int slot_idx = L->is_swa ? (pos % cfg->window) : pos;
                    HostKVBF16Params bp = {kv_dim, slot_idx * kv_dim};
                    [enc setComputePipelineState:g_cp_kv_bf16];
                    [enc setBuffer:g_ws_buf offset:k_conv_off atIndex:0];
                    [enc setBuffer:g_ws_buf offset:v_conv_off atIndex:1];
                    [enc setBuffer:kb offset:0 atIndex:2];
                    [enc setBuffer:vb offset:0 atIndex:3];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((kv_dim + 127) / 128), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    HostBF16AttnParams ap = {heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                             L->is_swa, cfg->window, pos, start_pos, inv_sqrt_d};
                    [enc setComputePipelineState:p_bf16_attn];
                    [enc setBuffer:g_ws_buf offset:q_off atIndex:0];
                    [enc setBuffer:g_ws_buf offset:r_off atIndex:1];
                    [enc setBuffer:g_ws_buf offset:sink_off atIndex:2];
                    [enc setBuffer:g_ws_buf offset:gate_off atIndex:3];
                    [enc setBuffer:rpb offset:0 atIndex:4];
                    [enc setBuffer:kb offset:0 atIndex:5];
                    [enc setBuffer:vb offset:0 atIndex:6];
                    [enc setBuffer:g_ws_buf offset:attn_out_off atIndex:7];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (!wo_gemm) {
                    metal_encode_matvec_ext(enc, L->wo.raw_buf, L->wo.scale_buf,
                                            g_ws_buf, attn_out_off, g_ws_buf, wo_out_off,
                                            L->wo.rows, L->wo.cols, L->wo.kind, L->wo.global_scale);
                    if (L->phys % cfg->attn_res_block_size == 0) {
                        enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, blocks_off + (size_t)n_blocks * hidden_b, hidden);
                        n_blocks++;
                        enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                                      S->attn_conv_hist, g_ws_buf, cur_off, g_dummy_buf, 0, 0, hidden, cfg->sconv_k, 1, 0);
                    } else {
                        enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                                      S->attn_conv_hist, g_ws_buf, cur_off, g_ws_buf, cur_off, 1, hidden, cfg->sconv_k, 1, 0);
                    }
                    enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                                     normed_st_off, L->mlp_res_q_buf, 1, ffn_in_off, hidden, cfg->norm_eps);
                    size_t mlp_in_off = ffn_in_off;
                    if (has_msg) {
                        enc_copy(enc, g_batch_buf, in_bank + (size_t)tok * 16 * hidden_b, g_ws_buf, bank_off, (n_bank + 1) * hidden);
                        enc_attn_res(enc, g_ws_buf, bank_off, n_bank + 1,
                                     normed_st_off, L->msg_q_buf, 4, msgs_off, hidden, cfg->norm_eps);
                        enc_loop_ctrl(enc, g_ws_buf, ffn_in_off, msgs_off + 3 * hidden_b, norm_qkv_off,
                                      gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                      &L->ctrl_down[3], &L->ctrl_gain[3], &L->ctrl_forget[3], hidden, cfg->norm_eps);
                        mlp_in_off = norm_qkv_off;
                    }
                    enc_rms(enc, g_ws_buf, mlp_in_off, L->mlp_norm_buf, g_ws_buf, normed_mlp_off, 1, hidden, cfg->norm_eps);
                    metal_encode_matvec_ext(enc, L->router.raw_buf, L->router.scale_buf,
                                            g_ws_buf, normed_mlp_off, g_ws_buf, router_off,
                                            L->router.rows, L->router.cols, L->router.kind, L->router.global_scale);
                    HostRouteParams rtp = {cfg->experts, k_act, L->router_bias_buf != NULL ? 1 : 0, cfg->route_scale};
                    [enc setComputePipelineState:g_cp_route];
                    [enc setBuffer:g_ws_buf offset:router_off atIndex:0];
                    [enc setBuffer:rbb offset:0 atIndex:1];
                    [enc setBuffer:g_batch_buf offset:out_ids + (size_t)tok * (size_t)k_act * sizeof(int) atIndex:2];
                    [enc setBuffer:g_batch_buf offset:out_wts + (size_t)tok * (size_t)k_act * sizeof(float) atIndex:3];
                    [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    enc_copy(enc, g_ws_buf, cur_off, g_batch_buf, out_cur + (size_t)tok * hidden_b, hidden);
                    if (n_blocks > 0) {
                        enc_copy(enc, g_ws_buf, blocks_off, g_batch_buf, out_blk + (size_t)tok * 16 * hidden_b, n_blocks * hidden);
                    }
                    enc_copy(enc, g_ws_buf, normed_mlp_off, g_batch_buf, out_norm + (size_t)tok * hidden_b, hidden);
                } else {
                    enc_copy(enc, g_ws_buf, attn_out_off, g_batch_buf, gemm_a + (size_t)tok * (size_t)wo_cols * sizeof(float), wo_cols);
                }
            }
            } else {
                enc_rms(enc, g_batch_buf, gemm_v_in, NULL, g_batch_buf, gemm_v_in,
                        n_tok * kv_heads, head_dim, cfg->norm_eps);
                enc_kv_store_batch(enc, g_batch_buf, gemm_k_in, g_batch_buf, gemm_v_in, kb, vb,
                                   kv_dim, S->kv_q4_bytes, pos0, n_tok, L->is_swa, cfg->window, S->is_q4);
                enc_pack_rows(enc, g_batch_buf, gemm_q_out, g_batch_buf, gemm_pq, n_tok, q_dim, q_rows, 0, q_dim);
                enc_pack_rows(enc, g_batch_buf, gemm_q_out, g_batch_buf, gemm_pg, n_tok, q_dim, q_rows, q_dim, q_dim);
                enc_pack_rows(enc, g_batch_buf, gemm_q_out, g_batch_buf, gemm_pr, n_tok, r_dim, q_rows, 2 * q_dim, r_dim);
                enc_pack_rows(enc, g_batch_buf, gemm_q_out, g_batch_buf, gemm_ps, n_tok, heads, q_rows, 2 * q_dim + r_dim, heads);
                metal_encode_attn_batch_ext(enc,
                                            g_batch_buf, gemm_pq, g_batch_buf, gemm_pr,
                                            g_batch_buf, gemm_ps, g_batch_buf, gemm_pg,
                                            rpb, kb, vb, g_batch_buf, gemm_a,
                                            heads, kv_heads, head_dim, cfg->d_rel, L->rel_limit,
                                            L->is_swa, cfg->window, pos0, n_tok, inv_sqrt_d, S->is_q4);
            }
            if (wo_gemm) {
                metal_encode_q8_gemm_ext(enc, L->wo.raw_buf, L->wo.scale_buf,
                                         g_batch_buf, gemm_a, g_batch_buf, gemm_wo, wo_rows, wo_cols, n_tok);
                if ((has_msg && !(g_cp_bank_msg && L->msg_q_buf &&
                                  (L->ctrl_down[3].kind == 0 || L->ctrl_down[3].kind == 1) &&
                                  L->ctrl_down[3].cols == 2 * hidden &&
                                  L->ctrl_gain[3].kind == L->ctrl_down[3].kind &&
                                  L->ctrl_forget[3].kind == L->ctrl_down[3].kind)) ||
                    !g_cp_mlp_res || !g_cp_route_batch || wo_rows != hidden ||
                    (L->router.kind != 0 && L->router.kind != 1 && L->router.kind != 4) ||
                    (L->router.kind == 0 && !g_cp_f32_gemm)) {
                for (int tok = 0; tok < n_tok; tok++) {
                    int n_blocks = n_blocks0;
                    enc_copy(enc, g_batch_buf, in_cur + (size_t)tok * hidden_b, g_ws_buf, cur_off, hidden);
                    if (n_blocks0 > 0) {
                        enc_copy(enc, g_batch_buf, in_blk + (size_t)tok * 16 * hidden_b, g_ws_buf, blocks_off, n_blocks0 * hidden);
                    }
                    enc_copy(enc, g_batch_buf, gemm_wo + (size_t)tok * (size_t)wo_rows * sizeof(float), g_ws_buf, wo_out_off, wo_rows);
                    if (L->phys % cfg->attn_res_block_size == 0) {
                        enc_copy(enc, g_ws_buf, cur_off, g_ws_buf, blocks_off + (size_t)n_blocks * hidden_b, hidden);
                        n_blocks++;
                        enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                                      S->attn_conv_hist, g_ws_buf, cur_off, g_dummy_buf, 0, 0, hidden, cfg->sconv_k, 1, 0);
                    } else {
                        enc_sconv_res(enc, g_ws_buf, wo_out_off, L->attn_conv_w_buf, g_dummy_buf, 0, 0,
                                      S->attn_conv_hist, g_ws_buf, cur_off, g_ws_buf, cur_off, 1, hidden, cfg->sconv_k, 1, 0);
                    }
                    enc_attn_res_cur(enc, g_ws_buf, blocks_off, n_blocks, cur_off,
                                     normed_st_off, L->mlp_res_q_buf, 1, ffn_in_off, hidden, cfg->norm_eps);
                    size_t mlp_in_off = ffn_in_off;
                    if (has_msg) {
                        enc_copy(enc, g_batch_buf, in_bank + (size_t)tok * 16 * hidden_b, g_ws_buf, bank_off, (n_bank + 1) * hidden);
                        enc_attn_res(enc, g_ws_buf, bank_off, n_bank + 1,
                                     normed_st_off, L->msg_q_buf, 4, msgs_off, hidden, cfg->norm_eps);
                        enc_loop_ctrl(enc, g_ws_buf, ffn_in_off, msgs_off + 3 * hidden_b, norm_qkv_off,
                                      gate_in_off, ctrl_gate_off, ctrl_gain_off, ctrl_forg_off,
                                      &L->ctrl_down[3], &L->ctrl_gain[3], &L->ctrl_forget[3], hidden, cfg->norm_eps);
                        mlp_in_off = norm_qkv_off;
                    }
                    enc_rms(enc, g_ws_buf, mlp_in_off, L->mlp_norm_buf, g_ws_buf, normed_mlp_off, 1, hidden, cfg->norm_eps);
                    metal_encode_matvec_ext(enc, L->router.raw_buf, L->router.scale_buf,
                                            g_ws_buf, normed_mlp_off, g_ws_buf, router_off,
                                            L->router.rows, L->router.cols, L->router.kind, L->router.global_scale);
                    HostRouteParams rtp = {cfg->experts, k_act, L->router_bias_buf != NULL ? 1 : 0, cfg->route_scale};
                    [enc setComputePipelineState:g_cp_route];
                    [enc setBuffer:g_ws_buf offset:router_off atIndex:0];
                    [enc setBuffer:rbb offset:0 atIndex:1];
                    [enc setBuffer:g_batch_buf offset:out_ids + (size_t)tok * (size_t)k_act * sizeof(int) atIndex:2];
                    [enc setBuffer:g_batch_buf offset:out_wts + (size_t)tok * (size_t)k_act * sizeof(float) atIndex:3];
                    [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    enc_copy(enc, g_ws_buf, cur_off, g_batch_buf, out_cur + (size_t)tok * hidden_b, hidden);
                    if (n_blocks > 0) {
                        enc_copy(enc, g_ws_buf, blocks_off, g_batch_buf, out_blk + (size_t)tok * 16 * hidden_b, n_blocks * hidden);
                    }
                    enc_copy(enc, g_ws_buf, normed_mlp_off, g_batch_buf, out_norm + (size_t)tok * hidden_b, hidden);
                }
                } else {
                    int push = (L->phys % cfg->attn_res_block_size == 0);
                    int n_blk = n_blocks0 + (push ? 1 : 0);
                    if (in_blk != out_blk) {
                        enc_copy(enc, g_batch_buf, in_blk, g_batch_buf, out_blk, n_tok * 16 * hidden);
                    }
                    if (push) {
                        enc_pack_rows(enc, g_batch_buf, in_cur, g_batch_buf,
                                      out_blk + (size_t)n_blocks0 * hidden_b,
                                      n_tok, hidden, hidden, 0, 16 * hidden);
                    }
                    enc_sconv_batch(enc, g_batch_buf, gemm_wo, hidden,
                                    L->attn_conv_w_buf, g_dummy_buf, 0, 0, 0,
                                    S->attn_conv_hist, g_batch_buf, out_cur,
                                    g_batch_buf, in_cur, push ? 0 : 1, hidden,
                                    hidden, cfg->sconv_k, 1, 0, n_tok);
                    id<MTLBuffer> qb = L->mlp_res_q_buf ? (__bridge id<MTLBuffer>)L->mlp_res_q_buf : g_dummy_buf;
                    int msg_fast = has_msg && g_cp_bank_msg && L->msg_q_buf &&
                        (L->ctrl_down[3].kind == 0 || L->ctrl_down[3].kind == 1) &&
                        L->ctrl_down[3].cols == 2 * hidden &&
                        L->ctrl_gain[3].kind == L->ctrl_down[3].kind &&
                        L->ctrl_forget[3].kind == L->ctrl_down[3].kind;
                    size_t ffn_off = msg_fast ? gemm_v_in : out_norm;
                    HostMLPResBatchParams mp = {n_blk, hidden, cfg->norm_eps, 1.0f / sqrtf((float)hidden), 16};
                    [enc setComputePipelineState:g_cp_mlp_res];
                    [enc setBuffer:g_batch_buf offset:out_blk atIndex:0];
                    [enc setBuffer:g_batch_buf offset:out_cur atIndex:1];
                    [enc setBuffer:qb offset:0 atIndex:2];
                    [enc setBuffer:g_batch_buf offset:ffn_off atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (msg_fast) {
                        struct { int n_states; int dim; float eps; float scale; int bank_stride; } bp =
                            {n_bank + 1, hidden, cfg->norm_eps, 1.0f / sqrtf((float)hidden), 16};
                        [enc setComputePipelineState:g_cp_bank_msg];
                        [enc setBuffer:g_batch_buf offset:in_bank atIndex:0];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->msg_q_buf offset:3 * hidden_b atIndex:1];
                        [enc setBuffer:g_batch_buf offset:gemm_k_in atIndex:2];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        if (L->ctrl_down[3].kind == 1) {
                            enc_loop_ctrl_bf16_batch(enc, g_batch_buf, ffn_off, g_batch_buf, gemm_k_in, g_batch_buf, out_norm,
                                                     g_batch_buf, ctrl_ra, g_batch_buf, ctrl_rb, g_batch_buf, ctrl_gate,
                                                     g_batch_buf, ctrl_cat, &L->ctrl_down[3], &L->ctrl_gain[3], &L->ctrl_forget[3],
                                                     n_tok, hidden, cfg->norm_eps);
                        } else {
                            enc_loop_ctrl_f32_batch(enc, g_batch_buf, ffn_off, g_batch_buf, gemm_k_in, g_batch_buf, out_norm,
                                                    g_batch_buf, ctrl_ra, g_batch_buf, ctrl_rb, g_batch_buf, ctrl_gate,
                                                    &L->ctrl_down[3], &L->ctrl_gain[3], &L->ctrl_forget[3],
                                                    n_tok, hidden, cfg->norm_eps);
                        }
                    }
                    enc_rms(enc, g_batch_buf, out_norm, L->mlp_norm_buf, g_batch_buf, out_norm, n_tok, hidden, cfg->norm_eps);
                    if (L->router.kind == 4) {
                        metal_encode_q8_gemm_ext(enc, L->router.raw_buf, L->router.scale_buf,
                                                 g_batch_buf, out_norm, g_batch_buf, gemm_pq,
                                                 L->router.rows, L->router.cols, n_tok);
                    } else if (L->router.kind == 0) {
                        struct { int rows; int cols; int nb; } fp = {L->router.rows, L->router.cols, n_tok};
                        [enc setComputePipelineState:g_cp_f32_gemm];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->router.raw_buf offset:0 atIndex:0];
                        [enc setBuffer:g_batch_buf offset:out_norm atIndex:1];
                        [enc setBuffer:g_batch_buf offset:gemm_pq atIndex:2];
                        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((L->router.rows + 7) / 8), (NSUInteger)((n_tok + 15) / 16), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        metal_encode_bf16_multi_ext(enc, L->router.raw_buf,
                                                    g_batch_buf, out_norm, g_batch_buf, gemm_pq,
                                                    L->router.rows, L->router.cols, n_tok);
                    }
                    HostRouteParams rtp = {cfg->experts, k_act, L->router_bias_buf != NULL ? 1 : 0, cfg->route_scale};
                    [enc setComputePipelineState:g_cp_route_batch];
                    [enc setBuffer:g_batch_buf offset:gemm_pq atIndex:0];
                    [enc setBuffer:rbb offset:0 atIndex:1];
                    [enc setBuffer:g_batch_buf offset:out_ids atIndex:2];
                    [enc setBuffer:g_batch_buf offset:out_wts atIndex:3];
                    [enc setBytes:&rtp length:sizeof(rtp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
        }
        if (ext_enc == nil) {
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                g_batch_fail = 7;
                return 0;
            }
            static int prof_pre = -1;
            if (prof_pre < 0) prof_pre = getenv("INKLING_PROF_PRE") != NULL ? 1 : 0;
            if (prof_pre) {
                static int printed = 0;
                if (printed < 50) {
                    printed++;
                    double gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                    fprintf(stderr, "pre_moe phys=%2d swa=%d q4=%d msg=%d qg=%d wg=%d cb=%d rk=%d gpu=%.2fms (n=%d)\n",
                            L->phys, L->is_swa, S->is_q4, has_msg, q_gemm, wo_gemm, ctrl_batch,
                            L->router.kind,
                            gpu_ms, n_tok);
                }
            }
        }
    }
    if (pipe_mode) {
        if (ext_enc == nil) {
            memcpy(ids, bb + out_ids, id_bytes);
            memcpy(weights, bb + out_wts, wt_bytes);
        }
        g_pipe_n_blocks = n_blocks_out;
        g_pipe_cur_idx = 1 - g_pipe_cur_idx;
        return 1;
    }
    memcpy(curs, bb + out_cur, cur_bytes);
    if (n_blocks_out > n_blocks0) {
        for (int tok = 0; tok < n_tok; tok++) {
            size_t bo = ((size_t)tok * 16 + (size_t)n_blocks0) * hidden_b;
            memcpy((uint8_t *)blocks + bo, bb + out_blk + bo, hidden_b);
        }
    }
    memcpy(normed, bb + out_norm, cur_bytes);
    memcpy(ids, bb + out_ids, id_bytes);
    memcpy(weights, bb + out_wts, wt_bytes);
    *n_blocks = n_blocks_out;
    return 1;
}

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
                       float *weights) {
    return metal_core_pre_moe_ex(cfg, layer, slot, expert_res_handles, n_expert_res,
                                 n_tok, pos0, taus, 0, 0, nil, curs, blocks, n_blocks,
                                 banks, n_bank, bank_out, normed, ids, weights);
}

int metal_core_pipe_pre_moe(const GPUCoreConfig *cfg,
                            const GPUCoreLayer *layer,
                            const GPUCoreSlot *slot,
                            int n_tok,
                            int pos0,
                            const float *taus,
                            int has_msg,
                            int *ids,
                            float *weights) {
    return metal_core_pre_moe_ex(cfg, layer, slot, NULL, 0,
                                 n_tok, pos0, taus, 1, has_msg, nil, NULL, NULL, NULL,
                                 NULL, 0, NULL, NULL, ids, weights);
}

int metal_core_pipe_run_layers(const GPUCoreConfig *cfg,
                               const GPUCoreLayer *layers,
                               const GPUCoreSlot *slots,
                               int n_layers,
                               void **expert_res_handles,
                               int n_expert_res,
                               int n_tok,
                               int pos0,
                               const float *taus,
                               int has_msg) {
    if (!g_core_ready || !g_batch_buf || !g_cp_moe_prep || !g_cp_moe_gather || !cfg || !layers || !slots ||
        n_layers <= 0 || n_tok <= 0 || n_tok > 1024 || !taus) { g_batch_fail = 11; return 0; }
    id<MTLComputePipelineState> p_situ_ind = metal_get_situ_ind_pso();
    id<MTLComputePipelineState> p_reduce = metal_get_moe_reduce_pso();
    id<MTLBuffer> fp8_lut = metal_get_fp8_lut();
    if (!p_situ_ind || !p_reduce) { g_batch_fail = 12; return 0; }
    for (int i = 0; i < n_layers; i++) {
        if (!layers[i].expert_table_buf || !layers[i].mlp_conv_w_buf || !slots[i].mlp_conv_hist) { g_batch_fail = 13; return 0; }
        if (!metal_get_mm32_pso(layers[i].w13_ggml_type) || !metal_get_mm32_pso(layers[i].w2_ggml_type)) { g_batch_fail = 14; return 0; }
    }
    int hidden = cfg->hidden;
    int inter = cfg->inter;
    int k_act = cfg->active_experts;
    int n_exp = cfg->experts;
    if (n_exp <= 0 || n_exp > 128 || (hidden & 3)) { g_batch_fail = 15; return 0; }
    int sum_nb_max = n_tok * k_act;
    int max_tiles = n_exp + (sum_nb_max >> 5) + 4;

    size_t d13_off = 0;
    size_t d2_off = align256c(d13_off + (size_t)max_tiles * 48);
    size_t ind_off = align256c(d2_off + (size_t)max_tiles * 48);
    size_t exp_tok_off = align256c(ind_off + 64);
    size_t exp_j_off = align256c(exp_tok_off + (size_t)n_exp * 1024 * sizeof(int));
    size_t tile_tok_off = align256c(exp_j_off + (size_t)n_exp * 1024 * sizeof(int));
    size_t slot_off = align256c(tile_tok_off + (size_t)sum_nb_max * sizeof(int));
    size_t x_off = align256c(slot_off + (size_t)sum_nb_max * sizeof(int));
    size_t w13_off = align256c(x_off + (size_t)sum_nb_max * (size_t)hidden * sizeof(float));
    size_t act_off = align256c(w13_off + (size_t)sum_nb_max * (size_t)(2 * inter) * sizeof(float));
    size_t w2_off = align256c(act_off + (size_t)sum_nb_max * (size_t)inter * sizeof(float));
    size_t need = align256c(w2_off + (size_t)sum_nb_max * (size_t)hidden * sizeof(float));

    id<MTLBuffer> scr = metal_get_gguf_scratch_buf(need);
    if (!scr) { g_batch_fail = 16; return 0; }
    uint64_t scr_addr = [scr gpuAddress];

    int prof = getenv("INKLING_PROF_PIPE") != NULL;
    double t_pre = 0, t_prep = 0, t_p13 = 0, t_situ = 0, t_p2 = 0, t_red = 0, t_post = 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (n_expert_res > 0 && expert_res_handles) {
            for (int r = 0; r < n_expert_res; r++) {
                [enc useResource:(__bridge id<MTLResource>)expert_res_handles[r] usage:MTLResourceUsageRead];
            }
        }
        #define PROF_SYNC(acc) do { \
            if (prof) { \
                [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted]; \
                double now = CFAbsoluteTimeGetCurrent(); acc += (now - t0) * 1000.0; t0 = now; \
                cmd = [metal_get_queue() commandBuffer]; enc = [cmd computeCommandEncoder]; \
                if (n_expert_res > 0 && expert_res_handles) { \
                    for (int r = 0; r < n_expert_res; r++) [enc useResource:(__bridge id<MTLResource>)expert_res_handles[r] usage:MTLResourceUsageRead]; \
                } \
            } \
        } while (0)
        for (int i = 0; i < n_layers; i++) {
            const GPUCoreLayer *L = &layers[i];
            const GPUCoreSlot *S = &slots[i];
            double t0 = prof ? CFAbsoluteTimeGetCurrent() : 0;
            if (!metal_core_pre_moe_ex(cfg, L, S, NULL, 0, n_tok, pos0, taus, 1, has_msg, enc,
                                         NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL)) {
                g_batch_fail = 17;
                [enc endEncoding];
                return 0;
            }
            PROF_SYNC(t_pre);
            id<MTLComputePipelineState> p13_64 = metal_get_mm64_pso(L->w13_ggml_type);
            id<MTLComputePipelineState> p2_64 = metal_get_mm64_pso(L->w2_ggml_type);
            id<MTLComputePipelineState> p13 = p13_64 ? p13_64 : metal_get_mm32_pso(L->w13_ggml_type);
            id<MTLComputePipelineState> p2 = p2_64 ? p2_64 : metal_get_mm32_pso(L->w2_ggml_type);
            struct {
                int n_tok, k_act, n_exp, hidden, inter;
                uint64_t scratch_addr, x_off, w13_off, act_off, w2_off;
                int rtile13, rtile2;
            } pp = {n_tok, k_act, n_exp, hidden, inter, scr_addr, x_off, w13_off, act_off, w2_off,
                    p13_64 ? 64 : 32, p2_64 ? 64 : 32};
            [enc setComputePipelineState:g_cp_moe_prep];
            [enc setBuffer:g_batch_buf offset:g_pipe_ids_off atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->expert_table_buf offset:0 atIndex:1];
            [enc setBuffer:scr offset:d13_off atIndex:2];
            [enc setBuffer:scr offset:d2_off atIndex:3];
            [enc setBuffer:scr offset:ind_off atIndex:4];
            [enc setBuffer:scr offset:exp_tok_off atIndex:5];
            [enc setBuffer:scr offset:exp_j_off atIndex:6];
            [enc setBuffer:scr offset:tile_tok_off atIndex:7];
            [enc setBuffer:scr offset:slot_off atIndex:8];
            [enc setBytes:&pp length:sizeof(pp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:g_cp_moe_gather];
            [enc setBuffer:g_batch_buf offset:g_pipe_norm_off atIndex:0];
            [enc setBuffer:scr offset:tile_tok_off atIndex:1];
            [enc setBuffer:scr offset:x_off atIndex:2];
            [enc setBytes:&hidden length:sizeof(hidden) atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:scr
                                   indirectBufferOffset:ind_off + 10 * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PROF_SYNC(t_prep);

            [enc setComputePipelineState:p13];
            [enc setBuffer:scr offset:d13_off atIndex:0];
            if (L->w13_ggml_type == 40) [enc setBuffer:fp8_lut offset:0 atIndex:1];
            [enc dispatchThreadgroupsWithIndirectBuffer:scr
                                   indirectBufferOffset:ind_off
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            PROF_SYNC(t_p13);

            struct { int total; float gb; float ub; } sp = {0, cfg->gate_beta, cfg->up_beta};
            [enc setComputePipelineState:p_situ_ind];
            [enc setBuffer:scr offset:w13_off atIndex:0];
            [enc setBuffer:scr offset:act_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc setBuffer:scr offset:ind_off atIndex:3];
            [enc dispatchThreadgroupsWithIndirectBuffer:scr
                                   indirectBufferOffset:ind_off + 3 * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            PROF_SYNC(t_situ);

            [enc setComputePipelineState:p2];
            [enc setBuffer:scr offset:d2_off atIndex:0];
            if (L->w2_ggml_type == 40) [enc setBuffer:fp8_lut offset:0 atIndex:1];
            [enc dispatchThreadgroupsWithIndirectBuffer:scr
                                   indirectBufferOffset:ind_off + 6 * sizeof(uint32_t)
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            PROF_SYNC(t_p2);

            struct { int n_tok; int hidden; int k; } rp = {n_tok, hidden, k_act};
            [enc setComputePipelineState:p_reduce];
            [enc setBuffer:scr offset:w2_off atIndex:0];
            [enc setBuffer:scr offset:slot_off atIndex:1];
            [enc setBuffer:g_batch_buf offset:g_pipe_wts_off atIndex:2];
            [enc setBuffer:g_batch_buf offset:g_pipe_moe_off atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)hidden, (NSUInteger)n_tok, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            PROF_SYNC(t_red);

            size_t cur_in = g_pipe_cur_off[g_pipe_cur_idx];
            size_t cur_out = g_pipe_cur_off[1 - g_pipe_cur_idx];
            metal_core_encode_post_moe_ext((__bridge void *)enc, cfg, L->mlp_conv_w_buf, S->mlp_conv_hist, n_tok,
                                           (__bridge void *)g_batch_buf, cur_in, g_pipe_moe_off, cur_out);
            PROF_SYNC(t_post);
            g_pipe_cur_idx = 1 - g_pipe_cur_idx;
        }
        #undef PROF_SYNC
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (prof) {
            fprintf(stderr, "PROF_PIPE(%d layers, n=%d): pre=%.1fms prep=%.1fms p13=%.1fms situ=%.1fms p2=%.1fms red=%.1fms post=%.1fms\n",
                    n_layers, n_tok, t_pre, t_prep, t_p13, t_situ, t_p2, t_red, t_post);
            fflush(stderr);
        }
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "pipe_run_layers FAIL status=%ld err=%s\n", (long)cmd.status, cmd.error ? [[cmd.error localizedDescription] UTF8String] : "none");
            g_batch_fail = 10;
            return 0;
        }
    }
    return 1;
}

int metal_core_post_moe(const GPUCoreConfig *cfg,
                        void *mlp_conv_w,
                        void *mlp_conv_hist,
                        int n_tok,
                        float *curs,
                        const float *moe) {
    g_batch_fail = 0;
    if (!g_core_ready || !g_ws_buf || !cfg || !mlp_conv_w || !mlp_conv_hist ||
        n_tok <= 0 || n_tok > 256 || !curs || !moe) {
        g_batch_fail = 8;
        return 0;
    }
    int hidden = cfg->hidden;
    size_t hidden_b = (size_t)hidden * sizeof(float);
    size_t cur_bytes = (size_t)n_tok * hidden_b;
    size_t in_cur = 0;
    size_t in_moe = align256c(cur_bytes);
    size_t out_cur = align256c(in_moe + cur_bytes);
    size_t need = align256c(out_cur + cur_bytes);
    if (!ensure_batch_buf(need)) {
        g_batch_fail = 5;
        return 0;
    }
    uint8_t *bb = (uint8_t *)[g_batch_buf contents];
    memcpy(bb + in_cur, curs, cur_bytes);
    memcpy(bb + in_moe, moe, cur_bytes);
    size_t ws_cur = 0;
    size_t ws_moe = align256c(hidden_b);
    (void)ws_cur;
    (void)ws_moe;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [metal_get_queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        enc_sconv_batch(enc, g_batch_buf, in_moe, hidden,
                        mlp_conv_w, g_dummy_buf, 0, 0, 0,
                        mlp_conv_hist, g_batch_buf, out_cur,
                        g_batch_buf, in_cur, 1, hidden,
                        hidden, cfg->sconv_k, 1, 0, n_tok);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            g_batch_fail = 9;
            return 0;
        }
    }
    memcpy(curs, bb + out_cur, cur_bytes);
    return 1;
}
