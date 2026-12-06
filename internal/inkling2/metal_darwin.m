//go:build darwin && arm64 && cgo

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "metal_darwin.h"

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_p_f32 = nil;
static id<MTLComputePipelineState> g_p_bf16 = nil;
static id<MTLComputePipelineState> g_p_nvfp4 = nil;
static id<MTLComputePipelineState> g_p_nvfp4_moe = nil;
static id<MTLComputePipelineState> g_p_mxfp8 = nil;
static id<MTLComputePipelineState> g_p_q8_0 = nil;
static id<MTLComputePipelineState> g_p_q8_0_gemm = nil;
static id<MTLComputePipelineState> g_p_q8_0_gemm_mm = nil;
static id<MTLComputePipelineState> g_p_q8_0_gemm_slice = nil;
static id<MTLComputePipelineState> g_p_q8_0_multi = nil;
static id<MTLComputePipelineState> g_p_bf16_multi = nil;
static id<MTLComputePipelineState> g_p_nvfp4_multi = nil;
static id<MTLComputePipelineState> g_p_nvfp4_qmv = nil;
static id<MTLComputePipelineState> g_p_situ = nil;
static id<MTLComputePipelineState> g_p_situ_ind = nil;
static id<MTLComputePipelineState> g_p_wsum = nil;
static id<MTLComputePipelineState> g_p_attn = nil;
static id<MTLComputePipelineState> g_p_ggml_ind[64];
static id<MTLComputePipelineState> g_p_ggml_multi[64];
static id<MTLComputePipelineState> g_p_iq2_xxs_multi_id = nil;
static id<MTLComputePipelineState> g_p_iq1_s_multi_id = nil;
static id<MTLComputePipelineState> g_p_q2_0_multi_id = nil;
static id<MTLComputePipelineState> g_p_iq1_s_row = nil;
static id<MTLComputePipelineState> g_p_q2_0_row = nil;
static id<MTLComputePipelineState> g_p_iq1_s_l4 = nil;
static id<MTLComputePipelineState> g_p_q2_0_l4 = nil;
static id<MTLComputePipelineState> g_p_iq1_s_multi_id_1r = nil;
static id<MTLComputePipelineState> g_p_iq1_s_mm8 = nil;
static id<MTLComputePipelineState> g_p_iq1_s_mm32 = nil;
static id<MTLComputePipelineState> g_p_q2_0_mm32 = nil;
static id<MTLComputePipelineState> g_p_ggml_mm32[64];
static id<MTLComputePipelineState> g_p_ggml_mm64[64];
static id<MTLComputePipelineState> g_p_moe_reduce = nil;
static id<MTLComputePipelineState> g_p_q2_0_multi_id_1r = nil;
static id<MTLComputePipelineState> g_p_q4_attn_batch = nil;
static id<MTLComputePipelineState> g_p_bf16_attn_batch = nil;
static NSString *g_metal_ggml_src = nil;
static id<MTLBuffer> g_gguf_scratch = nil;
static size_t g_gguf_scratch_cap = 0;

void metal_set_ggml_source(const char *src) {
    if (src) {
        g_metal_ggml_src = [NSString stringWithUTF8String:src];
    }
}
static id<MTLBuffer> g_fp8_lut = nil;
static id<MTLBuffer> g_e2m1_lut = nil;
static id<MTLBuffer> g_ue8m0_lut = nil;
static id<MTLBuffer> g_io_buf = nil;
static size_t g_io_cap = 0;

static NSString *const kMetalSource = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MatParams {
    int rows;
    int cols;
    float global_scale;
};

// 4 simdgroups (128 threads) per threadgroup, 2 rows per simdgroup => 8 rows/TG.
kernel void f32_matvec(
    device const float *raw [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MatParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int cols = p.cols;
    device const float *w0 = raw + (size_t)r0 * cols;
    device const float *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int j = (int)lane; j < cols; j += 32) {
        float xv = x[j];
        a0 = fma(w0[j], xv, a0);
        if (has_r1) a1 = fma(w1[j], xv, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        out[r0] = a0;
        if (has_r1) out[r1] = a1;
    }
}

kernel void bf16_matvec(
    device const ushort *raw [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant MatParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_x[3072];
    int cols = p.cols;
    bool use_tg = (cols <= 3072);
    if (use_tg) {
        for (int j = (int)tid * 4; j < cols; j += 512) {
            *(threadgroup float4 *)(tg_x + j) = *(device const float4 *)(x + j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    device const ushort *w0 = raw + (size_t)r0 * cols;
    device const ushort *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    int cols4 = cols & ~3;
    int cols8 = cols & ~7;
    if (use_tg) {
        int j = (int)lane * 4;
        for (; j + 128 < cols8; j += 256) {
            float4 xv0 = *(threadgroup const float4 *)(tg_x + j);
            float4 xv1 = *(threadgroup const float4 *)(tg_x + j + 128);
            ushort4 u0a = *(device const ushort4 *)(w0 + j);
            ushort4 u0b = *(device const ushort4 *)(w0 + j + 128);
            a0 = fma(as_type<float4>(uint4(u0a) << 16), xv0, a0);
            a0 = fma(as_type<float4>(uint4(u0b) << 16), xv1, a0);
            if (has_r1) {
                ushort4 u1a = *(device const ushort4 *)(w1 + j);
                ushort4 u1b = *(device const ushort4 *)(w1 + j + 128);
                a1 = fma(as_type<float4>(uint4(u1a) << 16), xv0, a1);
                a1 = fma(as_type<float4>(uint4(u1b) << 16), xv1, a1);
            }
        }
        for (; j < cols4; j += 128) {
            float4 xv = *(threadgroup const float4 *)(tg_x + j);
            ushort4 u0 = *(device const ushort4 *)(w0 + j);
            a0 = fma(as_type<float4>(uint4(u0) << 16), xv, a0);
            if (has_r1) {
                ushort4 u1 = *(device const ushort4 *)(w1 + j);
                a1 = fma(as_type<float4>(uint4(u1) << 16), xv, a1);
            }
        }
    } else {
        for (int j = (int)lane * 4; j < cols4; j += 128) {
            float4 xv = *(device const float4 *)(x + j);
            ushort4 u0 = *(device const ushort4 *)(w0 + j);
            a0 = fma(as_type<float4>(uint4(u0) << 16), xv, a0);
            if (has_r1) {
                ushort4 u1 = *(device const ushort4 *)(w1 + j);
                a1 = fma(as_type<float4>(uint4(u1) << 16), xv, a1);
            }
        }
    }
    float s0 = a0.x + a0.y + a0.z + a0.w;
    float s1 = a1.x + a1.y + a1.z + a1.w;
    for (int j = cols4 + (int)lane; j < cols; j += 32) {
        float xv = x[j];
        s0 = fma(as_type<float>(uint(w0[j]) << 16), xv, s0);
        if (has_r1) s1 = fma(as_type<float>(uint(w1[j]) << 16), xv, s1);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (lane == 0) {
        out[r0] = s0;
        if (has_r1) out[r1] = s1;
    }
}

constant half kE2M1_H[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

kernel void nvfp4_matvec(
    device const uchar *raw [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatParams &p [[buffer(4)]],
    constant float *fp8_lut [[buffer(5)]],
    constant float *e2m1_lut [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    (void)e2m1_lut;
    threadgroup half tg_x[2304];
    int cols = p.cols;
    for (int j = (int)tid * 4; j < cols; j += 512) {
        *(threadgroup half4 *)(tg_x + j) = half4(*(device const float4 *)(x + j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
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
    acc0 = simd_sum(acc0) * p.global_scale;
    acc1 = simd_sum(acc1) * p.global_scale;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void mxfp8_matvec(
    device const uchar *raw [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatParams &p [[buffer(4)]],
    constant float *fp8_lut [[buffer(5)]],
    constant float *ue8m0_lut [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int cols = p.cols;
    int n_blocks = cols >> 5;
    device const uchar *w0 = raw + (size_t)r0 * cols;
    device const uchar *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;
    device const uchar *sc0 = scales + (size_t)r0 * n_blocks;
    device const uchar *sc1 = has_r1 ? (scales + (size_t)r1 * n_blocks) : sc0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = (int)lane; b < n_blocks; b += 32) {
        int j0 = b << 5;
        float d0 = 0.0f, d1 = 0.0f;
        for (int k = 0; k < 32; k += 4) {
            float4 xv = *(device const float4 *)(x + j0 + k);
            uchar4 u0 = *(device const uchar4 *)(w0 + j0 + k);
            d0 = fma(fp8_lut[u0.x], xv.x, d0);
            d0 = fma(fp8_lut[u0.y], xv.y, d0);
            d0 = fma(fp8_lut[u0.z], xv.z, d0);
            d0 = fma(fp8_lut[u0.w], xv.w, d0);
            if (has_r1) {
                uchar4 u1 = *(device const uchar4 *)(w1 + j0 + k);
                d1 = fma(fp8_lut[u1.x], xv.x, d1);
                d1 = fma(fp8_lut[u1.y], xv.y, d1);
                d1 = fma(fp8_lut[u1.z], xv.z, d1);
                d1 = fma(fp8_lut[u1.w], xv.w, d1);
            }
        }
        acc0 = fma(d0, ue8m0_lut[sc0[b]], acc0);
        if (has_r1) acc1 = fma(d1, ue8m0_lut[sc1[b]], acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void q8_0_matvec(
    device const char *raw [[buffer(0)]],
    device const half *scales [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant MatParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half tg_x[3072];
    int cols = p.cols;
    bool use_tg = (cols <= 3072);
    if (use_tg) {
        for (int j = (int)tid * 4; j < cols; j += 512) {
            *(threadgroup half4 *)(tg_x + j) = half4(*(device const float4 *)(x + j));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int n_blocks = cols >> 5;
    device const char *w0 = raw + (size_t)r0 * cols;
    device const char *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;
    device const half *sc0 = scales + (size_t)r0 * n_blocks;
    device const half *sc1 = has_r1 ? (scales + (size_t)r1 * n_blocks) : sc0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = (int)lane; b < n_blocks; b += 32) {
        int j0 = b << 5;
        half4 d0a = half4(0.0h), d0b = half4(0.0h);
        half4 d1a = half4(0.0h), d1b = half4(0.0h);
        for (int k = 0; k < 32; k += 8) {
            half4 xv0 = use_tg ? *(threadgroup const half4 *)(tg_x + j0 + k) : half4(*(device const float4 *)(x + j0 + k));
            half4 xv1 = use_tg ? *(threadgroup const half4 *)(tg_x + j0 + k + 4) : half4(*(device const float4 *)(x + j0 + k + 4));
            char4 u0a = *(device const char4 *)(w0 + j0 + k);
            char4 u0b = *(device const char4 *)(w0 + j0 + k + 4);
            d0a = fma(half4(u0a), xv0, d0a);
            d0b = fma(half4(u0b), xv1, d0b);
            if (has_r1) {
                char4 u1a = *(device const char4 *)(w1 + j0 + k);
                char4 u1b = *(device const char4 *)(w1 + j0 + k + 4);
                d1a = fma(half4(u1a), xv0, d1a);
                d1b = fma(half4(u1b), xv1, d1b);
            }
        }
        half4 s0 = d0a + d0b;
        acc0 = fma(float(s0.x + s0.y) + float(s0.z + s0.w), float(sc0[b]), acc0);
        if (has_r1) {
            half4 s1 = d1a + d1b;
            acc1 = fma(float(s1.x + s1.y) + float(s1.z + s1.w), float(sc1[b]), acc1);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

struct GemmQ8Params {
    int rows;
    int cols;
    int nb;
};

// One dispatch for a whole prefill chunk. Eight weight rows stay in threadgroup
// memory and are applied to every token with the same half reduction as q8_0_matvec.
kernel void q8_0_gemm(
    device const char *raw [[buffer(0)]],
    device const half *scales [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GemmQ8Params &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int cols = p.cols;
    int n_blocks = cols >> 5;
    int row_base = (int)tg_id * 8;
    if (row_base >= p.rows || cols > 3072 || (cols & 31)) return;

    int r_local = (int)sg_id * 2;
    int r0 = row_base + r_local;
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    device const char *w0 = raw + (size_t)r0 * (size_t)cols;
    device const char *w1 = has_r1 ? (raw + (size_t)r1 * (size_t)cols) : w0;
    device const half *sc0 = scales + (size_t)r0 * (size_t)n_blocks;
    device const half *sc1 = has_r1 ? (scales + (size_t)r1 * (size_t)n_blocks) : sc0;

    for (int base = 0; base < p.nb; base += 8) {
        int nleft = p.nb - base;
        if (nleft > 8) nleft = 8;
        float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b = (int)lane; b < n_blocks; b += 32) {
            int j0 = b << 5;
            float s0 = float(sc0[b]);
            float s1 = has_r1 ? float(sc1[b]) : 0.0f;
            char4 w0a[4], w0b[4], w1a[4], w1b[4];
            for (int t = 0; t < 4; t++) {
                w0a[t] = *(device const char4 *)(w0 + j0 + t * 8);
                w0b[t] = *(device const char4 *)(w0 + j0 + t * 8 + 4);
                if (has_r1) {
                    w1a[t] = *(device const char4 *)(w1 + j0 + t * 8);
                    w1b[t] = *(device const char4 *)(w1 + j0 + t * 8 + 4);
                }
            }
            for (int bi = 0; bi < nleft; bi++) {
                device const float *x = x_base + (size_t)(base + bi) * (size_t)cols + j0;
                half4 d0a = half4(0.0h), d0b = half4(0.0h);
                half4 d1a = half4(0.0h), d1b = half4(0.0h);
                for (int t = 0; t < 4; t++) {
                    half4 xv0 = half4(*(device const float4 *)(x + t * 8));
                    half4 xv1 = half4(*(device const float4 *)(x + t * 8 + 4));
                    d0a = fma(half4(w0a[t]), xv0, d0a);
                    d0b = fma(half4(w0b[t]), xv1, d0b);
                    if (has_r1) {
                        d1a = fma(half4(w1a[t]), xv0, d1a);
                        d1b = fma(half4(w1b[t]), xv1, d1b);
                    }
                }
                half4 sum0 = d0a + d0b;
                acc0[bi] = fma(float(sum0.x + sum0.y) + float(sum0.z + sum0.w), s0, acc0[bi]);
                if (has_r1) {
                    half4 sum1 = d1a + d1b;
                    acc1[bi] = fma(float(sum1.x + sum1.y) + float(sum1.z + sum1.w), s1, acc1[bi]);
                }
            }
        }
        for (int bi = 0; bi < nleft; bi++) {
            float v0 = simd_sum(acc0[bi]);
            float v1 = has_r1 ? simd_sum(acc1[bi]) : 0.0f;
            if (lane == 0) {
                out_base[(size_t)(base + bi) * (size_t)p.rows + (size_t)r0] = v0;
                if (has_r1) out_base[(size_t)(base + bi) * (size_t)p.rows + (size_t)r1] = v1;
            }
        }
    }
}

kernel void q8_0_gemm_mm(
    device const char *raw [[buffer(0)]],
    device const half *scales [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GemmQ8Params &p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    int base = (int)(tg_pos.y * 32);
    if ((int)(tg_pos.x * 32) >= p.rows || base >= p.nb || (p.cols & 31)) return;
    int cols = p.cols;
    int n_blocks = cols >> 5;
    int nleft = p.nb - base;
    if (nleft > 32) nleft = 32;

    int row_local = (int)lane & 7;
    int sub = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < p.rows;
    int safe_row = valid ? row : (p.rows - 1);
    device const char *wrow = raw + (size_t)safe_row * (size_t)cols;
    device const half *scrow = scales + (size_t)safe_row * (size_t)n_blocks;

    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;        // 0..31 (token within tile)
    int x_sub = tid & 3;        // 0..3  (8-element K chunk)
    bool x_valid = x_bi < nleft;
    device const float *x_tok = x_base + (size_t)(base + (x_valid ? x_bi : 0)) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];

    simdgroup_float8x8 acc[4];
    for (int panel = 0; panel < 4; panel++) {
        acc[panel] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (int b = 0; b < n_blocks; b++) {
        int k0 = b << 5;
        half sh = valid ? scrow[b] : 0.0h;
        device const char *w = wrow + k0 + sub * 8;
        char4 a = valid ? *(device const char4 *)(w) : char4(0);
        char4 c = valid ? *(device const char4 *)(w + 4) : char4(0);
        threadgroup half *dstw = &wtile[sg_id * 8 + row_local][sub * 8];
        *(threadgroup half4 *)(dstw) = half4(a) * sh;
        *(threadgroup half4 *)(dstw + 4) = half4(c) * sh;

        int xk = x_sub * 8;
        float4 xv0 = x_valid ? *(device const float4 *)(x_tok + k0 + xk) : float4(0.0f);
        float4 xv1 = x_valid ? *(device const float4 *)(x_tok + k0 + xk + 4) : float4(0.0f);
        xtile[xk + 0][x_bi] = half(xv0.x);
        xtile[xk + 1][x_bi] = half(xv0.y);
        xtile[xk + 2][x_bi] = half(xv0.z);
        xtile[xk + 3][x_bi] = half(xv0.w);
        xtile[xk + 4][x_bi] = half(xv1.x);
        xtile[xk + 5][x_bi] = half(xv1.y);
        xtile[xk + 6][x_bi] = half(xv1.z);
        xtile[xk + 7][x_bi] = half(xv1.w);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < 4; ki++) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, &wtile[sg_id * 8][ki * 8], 32, 0, false);
            for (int panel = 0; panel < 4; panel++) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, &xtile[ki * 8][panel * 8], 32, 0, false);
                simdgroup_multiply_accumulate(acc[panel], ma, mb, acc[panel]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base < p.rows) {
        for (int panel = 0; panel < 4; panel++) {
            simdgroup_store(acc[panel], cs[sg_id][panel], 8, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        int orow = row_base + (int)(lane & 7);
        int panel = (int)(lane >> 3);
        int b0 = panel * 8;
        if (orow < p.rows && b0 < nleft) {
            int b1 = min(b0 + 8, nleft);
            for (int bi = b0; bi < b1; bi++) {
                out_base[(size_t)(base + bi) * (size_t)p.rows + orow] = cs[sg_id][panel][(int)(lane & 7) * 8 + (bi - b0)];
            }
        }
    }
}

struct GemmQ8SliceParams {
    int rows;
    int dot_cols;
    int nb;
    int row_stride;
    int col0;
    int accumulate;
};

// Column slice of a Q8 matrix. accumulate=1 adds into the existing output.
kernel void q8_0_gemm_slice(
    device const char *raw [[buffer(0)]],
    device const half *scales [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GemmQ8SliceParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int dot = p.dot_cols;
    int n_blocks = dot >> 5;
    int row_blocks = p.row_stride >> 5;
    int row_base = (int)tg_id * 8;
    if (row_base >= p.rows || dot <= 0 || (dot & 31) || (p.col0 & 31)) return;
    int r0 = row_base + (int)sg_id * 2;
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    device const char *w0 = raw + (size_t)r0 * (size_t)p.row_stride + (size_t)p.col0;
    device const char *w1 = has_r1 ? (raw + (size_t)r1 * (size_t)p.row_stride + (size_t)p.col0) : w0;
    device const half *sc0 = scales + (size_t)r0 * (size_t)row_blocks + (size_t)(p.col0 >> 5);
    device const half *sc1 = has_r1 ? (scales + (size_t)r1 * (size_t)row_blocks + (size_t)(p.col0 >> 5)) : sc0;
    for (int base = 0; base < p.nb; base += 8) {
        int nleft = p.nb - base;
        if (nleft > 8) nleft = 8;
        float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b = (int)lane; b < n_blocks; b += 32) {
            int j0 = b << 5;
            float s0 = float(sc0[b]);
            float s1 = has_r1 ? float(sc1[b]) : 0.0f;
            char4 a0[4], b0[4], a1[4], b1[4];
            for (int t = 0; t < 4; t++) {
                a0[t] = *(device const char4 *)(w0 + j0 + t * 8);
                b0[t] = *(device const char4 *)(w0 + j0 + t * 8 + 4);
                if (has_r1) {
                    a1[t] = *(device const char4 *)(w1 + j0 + t * 8);
                    b1[t] = *(device const char4 *)(w1 + j0 + t * 8 + 4);
                }
            }
            for (int bi = 0; bi < nleft; bi++) {
                device const float *x = x_base + (size_t)(base + bi) * (size_t)dot + j0;
                half4 d0a = half4(0.0h), d0b = half4(0.0h);
                half4 d1a = half4(0.0h), d1b = half4(0.0h);
                for (int t = 0; t < 4; t++) {
                    half4 xv0 = half4(*(device const float4 *)(x + t * 8));
                    half4 xv1 = half4(*(device const float4 *)(x + t * 8 + 4));
                    d0a = fma(half4(a0[t]), xv0, d0a);
                    d0b = fma(half4(b0[t]), xv1, d0b);
                    if (has_r1) {
                        d1a = fma(half4(a1[t]), xv0, d1a);
                        d1b = fma(half4(b1[t]), xv1, d1b);
                    }
                }
                half4 sum0 = d0a + d0b;
                acc0[bi] = fma(float(sum0.x + sum0.y) + float(sum0.z + sum0.w), s0, acc0[bi]);
                if (has_r1) {
                    half4 sum1 = d1a + d1b;
                    acc1[bi] = fma(float(sum1.x + sum1.y) + float(sum1.z + sum1.w), s1, acc1[bi]);
                }
            }
        }
        for (int bi = 0; bi < nleft; bi++) {
            float v0 = simd_sum(acc0[bi]);
            float v1 = has_r1 ? simd_sum(acc1[bi]) : 0.0f;
            if (lane == 0) {
                size_t o0 = (size_t)(base + bi) * (size_t)p.rows + (size_t)r0;
                out_base[o0] = p.accumulate ? (out_base[o0] + v0) : v0;
                if (has_r1) {
                    size_t o1 = (size_t)(base + bi) * (size_t)p.rows + (size_t)r1;
                    out_base[o1] = p.accumulate ? (out_base[o1] + v1) : v1;
                }
            }
        }
    }
}

struct Moe8Params {
    int rows;
    int cols;
    int shared_x;
    float gs[8];
};

kernel void nvfp4_moe_matvec(
    device const uchar *raw0 [[buffer(0)]],
    device const uchar *raw1 [[buffer(1)]],
    device const uchar *raw2 [[buffer(2)]],
    device const uchar *raw3 [[buffer(3)]],
    device const uchar *raw4 [[buffer(4)]],
    device const uchar *raw5 [[buffer(5)]],
    device const uchar *raw6 [[buffer(6)]],
    device const uchar *raw7 [[buffer(7)]],
    device const uchar *sc_b0 [[buffer(8)]],
    device const uchar *sc_b1 [[buffer(9)]],
    device const uchar *sc_b2 [[buffer(10)]],
    device const uchar *sc_b3 [[buffer(11)]],
    device const uchar *sc_b4 [[buffer(12)]],
    device const uchar *sc_b5 [[buffer(13)]],
    device const uchar *sc_b6 [[buffer(14)]],
    device const uchar *sc_b7 [[buffer(15)]],
    device const float *x_base [[buffer(16)]],
    device float *out_base [[buffer(17)]],
    constant Moe8Params &p [[buffer(18)]],
    constant float *fp8_lut [[buffer(19)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int ei = (int)tg_pos.y;
    int cols = p.cols;
    device const float *x = p.shared_x ? x_base : (x_base + (size_t)ei * cols);
    threadgroup half tg_x[2304];
    for (int j = (int)tid * 4; j < cols; j += 512) {
        *(threadgroup half4 *)(tg_x + j) = half4(*(device const float4 *)(x + j));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int)(tg_pos.x * 8 + sg_id * 2);
    if (r0 >= p.rows) return;

    device const uchar *raw = raw0;
    device const uchar *scales = sc_b0;
    switch (ei) {
        case 1: raw = raw1; scales = sc_b1; break;
        case 2: raw = raw2; scales = sc_b2; break;
        case 3: raw = raw3; scales = sc_b3; break;
        case 4: raw = raw4; scales = sc_b4; break;
        case 5: raw = raw5; scales = sc_b5; break;
        case 6: raw = raw6; scales = sc_b6; break;
        case 7: raw = raw7; scales = sc_b7; break;
    }
    float gs = p.gs[ei];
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

struct MultiMatParams {
    int rows;
    int cols;
    int nb;
};

kernel void q8_0_mat_multi(
    device const char *raw [[buffer(0)]],
    device const half *scales [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant MultiMatParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int cols = p.cols;
    int n_blocks = cols >> 5;
    int nb = p.nb;
    device const char *w0 = raw + (size_t)r0 * cols;
    device const char *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;
    device const half *sc0 = scales + (size_t)r0 * n_blocks;
    device const half *sc1 = has_r1 ? (scales + (size_t)r1 * n_blocks) : sc0;

    float acc0[8] = {0}, acc1[8] = {0};
    for (int b = (int)lane; b < n_blocks; b += 32) {
        int j0 = b << 5;
        float s0 = float(sc0[b]);
        float s1 = has_r1 ? float(sc1[b]) : 0.0f;
        char4 w0v[8], w1v[8];
        for (int k = 0; k < 8; k++) {
            w0v[k] = *(device const char4 *)(w0 + j0 + k * 4);
            if (has_r1) w1v[k] = *(device const char4 *)(w1 + j0 + k * 4);
        }
        for (int bi = 0; bi < nb; bi++) {
            device const float *xb = x_base + (size_t)bi * cols + j0;
            half4 d0 = half4(0.0h), d1 = half4(0.0h);
            for (int k = 0; k < 8; k++) {
                half4 xv = half4(*(device const float4 *)(xb + k * 4));
                d0 = fma(half4(w0v[k]), xv, d0);
                if (has_r1) d1 = fma(half4(w1v[k]), xv, d1);
            }
            acc0[bi] = fma(float(d0.x + d0.y) + float(d0.z + d0.w), s0, acc0[bi]);
            if (has_r1) acc1[bi] = fma(float(d1.x + d1.y) + float(d1.z + d1.w), s1, acc1[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]);
        float v1 = has_r1 ? simd_sum(acc1[bi]) : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

kernel void bf16_mat_multi(
    device const ushort *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant MultiMatParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int cols = p.cols;
    int cols4 = cols & ~3;
    int nb = p.nb;
    device const ushort *w0 = raw + (size_t)r0 * cols;
    device const ushort *w1 = has_r1 ? (raw + (size_t)r1 * cols) : w0;

    float acc0[8] = {0}, acc1[8] = {0};
    for (int j = (int)lane * 4; j < cols4; j += 128) {
        ushort4 u0 = *(device const ushort4 *)(w0 + j);
        float4 f0 = as_type<float4>(uint4(u0) << 16);
        float4 f1 = float4(0.0f);
        if (has_r1) {
            ushort4 u1 = *(device const ushort4 *)(w1 + j);
            f1 = as_type<float4>(uint4(u1) << 16);
        }
        for (int bi = 0; bi < nb; bi++) {
            float4 xv = *(device const float4 *)(x_base + (size_t)bi * cols + j);
            acc0[bi] += dot(f0, xv);
            if (has_r1) acc1[bi] += dot(f1, xv);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]);
        float v1 = has_r1 ? simd_sum(acc1[bi]) : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

struct MultiNVFP4Params {
    int rows;
    int cols;
    int nb;
    float gs;
};

kernel void nvfp4_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const uchar *scales [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant MultiNVFP4Params &p [[buffer(4)]],
    constant float *fp8_lut [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int cols = p.cols;
    int stride = cols >> 1;
    int n_blocks = cols >> 4;
    int nb = p.nb;
    device const uchar *w0 = raw + (size_t)r0 * stride;
    device const uchar *w1 = has_r1 ? (raw + (size_t)r1 * stride) : w0;
    device const uchar *sc0 = scales + (size_t)r0 * n_blocks;
    device const uchar *sc1 = has_r1 ? (scales + (size_t)r1 * n_blocks) : sc0;

    float acc0[8] = {0}, acc1[8] = {0};
    for (int b = (int)lane; b < n_blocks; b += 32) {
        int j = b << 4;
        device const uchar *p0 = w0 + (b << 3);
        uchar4 b0a = *(device const uchar4 *)(p0);
        uchar4 b0b = *(device const uchar4 *)(p0 + 4);
        half4 w00 = half4(kE2M1_H[b0a.x & 15], kE2M1_H[b0a.x >> 4], kE2M1_H[b0a.y & 15], kE2M1_H[b0a.y >> 4]);
        half4 w01 = half4(kE2M1_H[b0a.z & 15], kE2M1_H[b0a.z >> 4], kE2M1_H[b0a.w & 15], kE2M1_H[b0a.w >> 4]);
        half4 w02 = half4(kE2M1_H[b0b.x & 15], kE2M1_H[b0b.x >> 4], kE2M1_H[b0b.y & 15], kE2M1_H[b0b.y >> 4]);
        half4 w03 = half4(kE2M1_H[b0b.z & 15], kE2M1_H[b0b.z >> 4], kE2M1_H[b0b.w & 15], kE2M1_H[b0b.w >> 4]);
        float s0 = fp8_lut[sc0[b]];

        half4 w10, w11, w12, w13;
        float s1 = 0.0f;
        if (has_r1) {
            device const uchar *p1 = w1 + (b << 3);
            uchar4 b1a = *(device const uchar4 *)(p1);
            uchar4 b1b = *(device const uchar4 *)(p1 + 4);
            w10 = half4(kE2M1_H[b1a.x & 15], kE2M1_H[b1a.x >> 4], kE2M1_H[b1a.y & 15], kE2M1_H[b1a.y >> 4]);
            w11 = half4(kE2M1_H[b1a.z & 15], kE2M1_H[b1a.z >> 4], kE2M1_H[b1a.w & 15], kE2M1_H[b1a.w >> 4]);
            w12 = half4(kE2M1_H[b1b.x & 15], kE2M1_H[b1b.x >> 4], kE2M1_H[b1b.y & 15], kE2M1_H[b1b.y >> 4]);
            w13 = half4(kE2M1_H[b1b.z & 15], kE2M1_H[b1b.z >> 4], kE2M1_H[b1b.w & 15], kE2M1_H[b1b.w >> 4]);
            s1 = fp8_lut[sc1[b]];
        }

        for (int bi = 0; bi < nb; bi++) {
            device const float *xb = x_base + (size_t)bi * cols + j;
            half4 x0 = half4(*(device const float4 *)(xb));
            half4 x1 = half4(*(device const float4 *)(xb + 4));
            half4 x2 = half4(*(device const float4 *)(xb + 8));
            half4 x3 = half4(*(device const float4 *)(xb + 12));
            half4 d0 = w00 * x0;
            d0 = fma(w01, x1, d0);
            d0 = fma(w02, x2, d0);
            d0 = fma(w03, x3, d0);
            acc0[bi] = fma(float(d0.x + d0.y) + float(d0.z + d0.w), s0, acc0[bi]);
            if (has_r1) {
                half4 d1 = w10 * x0;
                d1 = fma(w11, x1, d1);
                d1 = fma(w12, x2, d1);
                d1 = fma(w13, x3, d1);
                acc1[bi] = fma(float(d1.x + d1.y) + float(d1.z + d1.w), s1, acc1[bi]);
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? (simd_sum(acc1[bi]) * p.gs) : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

struct NVFP4MultiDesc {
    uint64_t raw;
    uint64_t scales;
    uint64_t x;
    uint64_t out;
    int nb;
    int rows;
    int cols;
    float gs;
};

// One simdgroup owns 8 output rows and 8 tokens. K advances by 128 in registers:
// each lane holds two fragment values and calls simdgroup MMA, with one barrier
// nowhere in the K loop. Lane map matches MLX qmv_mma (fm = row, fn = token pair).
kernel void nvfp4_qmv_mma(
    device const NVFP4MultiDesc *descs [[buffer(0)]],
    constant float *fp8_lut [[buffer(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    NVFP4MultiDesc d = descs[tg_pos.y];
    int row0 = (int)tg_pos.x * 8;
    if (row0 >= d.rows || (d.cols & 127) || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int stride = cols >> 1;
    int nsc = cols >> 4;
    short qid = (short)lane >> 2;
    short fm = (qid & 4) + (((short)lane >> 1) & 3);
    short fn = ((qid & 2) << 1) + (((short)lane & 1) << 1);
    int row = row0 + (int)fm;
    bool valid = row < d.rows;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)(valid ? row : row0) * (size_t)stride;
    device const uchar *srow = (device const uchar *)d.scales + (size_t)(valid ? row : row0) * (size_t)nsc;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;

    simdgroup_float8x8 Cmat = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int k = 0; k < cols; k += 128) {
        int kbase = k + 16 * (int)fm;
        float x0[16];
        float x1[16];
        for (int t = 0; t < 16; t++) {
            x0[t] = 0.0f;
            x1[t] = 0.0f;
        }
        if ((int)fn < nb) {
            device const float *xp = x_base + (size_t)fn * (size_t)cols + (size_t)kbase;
            for (int h = 0; h < 2; h++) {
                float4 v0 = *(device const float4 *)(xp + 8 * h);
                float4 v1 = *(device const float4 *)(xp + 8 * h + 4);
                x0[8 * h + 0] = v0.x; x0[8 * h + 1] = v0.y; x0[8 * h + 2] = v0.z; x0[8 * h + 3] = v0.w;
                x0[8 * h + 4] = v1.x; x0[8 * h + 5] = v1.y; x0[8 * h + 6] = v1.z; x0[8 * h + 7] = v1.w;
            }
        }
        if ((int)fn + 1 < nb) {
            device const float *xp = x_base + (size_t)((int)fn + 1) * (size_t)cols + (size_t)kbase;
            for (int h = 0; h < 2; h++) {
                float4 v0 = *(device const float4 *)(xp + 8 * h);
                float4 v1 = *(device const float4 *)(xp + 8 * h + 4);
                x1[8 * h + 0] = v0.x; x1[8 * h + 1] = v0.y; x1[8 * h + 2] = v0.z; x1[8 * h + 3] = v0.w;
                x1[8 * h + 4] = v1.x; x1[8 * h + 5] = v1.y; x1[8 * h + 6] = v1.z; x1[8 * h + 7] = v1.w;
            }
        }
        uint ws0 = 0, ws1 = 0, ws2 = 0, ws3 = 0;
        float sc0 = 0.0f, sc1 = 0.0f;
        if (valid) {
            device const uchar *wt = wrow + (size_t)(k >> 1) + (size_t)(8 * (int)fn);
            uint4 wv = *(device const uint4 *)(wt);
            ws0 = wv.x; ws1 = wv.y; ws2 = wv.z; ws3 = wv.w;
            int sci = (k + 16 * (int)fn) >> 4;
            sc0 = fp8_lut[srow[sci]];
            sc1 = fp8_lut[srow[sci + 1]];
        }
        uint ws[4] = {ws0, ws1, ws2, ws3};
        for (short g = 0; g < 4; g++) {
            uint lo = ws[g >> 1];
            uint hi = ws[2 + (g >> 1)];
            uint q = (g & 1) == 0 ? ((lo & 0xffffu) | (hi << 16)) : ((lo >> 16) | (hi & 0xffff0000u));
            for (short i = 0; i < 4; i++) {
                uint p = (q >> (4 * i)) & 0x000f000fu;
                float a0 = float(kE2M1_H[p & 15u]) * sc0;
                float a1 = float(kE2M1_H[(p >> 16) & 15u]) * sc1;
                short f = (short)(4 * g + i);
                simdgroup_float8x8 Amat;
                simdgroup_float8x8 Bmat;
                thread float2 &ae = reinterpret_cast<thread float2 &>(Amat.thread_elements());
                thread float2 &be = reinterpret_cast<thread float2 &>(Bmat.thread_elements());
                ae = float2(a0, a1);
                be = float2(x0[f], x1[f]);
                simdgroup_multiply_accumulate(Cmat, Amat, Bmat, Cmat);
            }
        }
    }
    thread float2 &ce = reinterpret_cast<thread float2 &>(Cmat.thread_elements());
    if (valid && (int)fn < nb) {
        out_base[(size_t)fn * (size_t)d.rows + (size_t)row] = ce.x * d.gs;
    }
    if (valid && (int)fn + 1 < nb) {
        out_base[(size_t)((int)fn + 1) * (size_t)d.rows + (size_t)row] = ce.y * d.gs;
    }
}

struct SituParams {
    int total;
    float gate_beta;
    float up_beta;
};

kernel void situ_batch(
    device const float *gate_up [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant SituParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= p.total) return;
    float g = gate_up[2 * gid];
    float u = gate_up[2 * gid + 1];
    float sig = 1.0f / (1.0f + exp(-g));
    dst[gid] = (p.gate_beta * tanh(g / p.gate_beta) * sig) * (p.up_beta * tanh(u / p.up_beta));
}

kernel void situ_batch_ind(
    device const float *gate_up [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant SituParams &p [[buffer(2)]],
    device const uint *ind [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = ind[9];
    if (gid >= total) return;
    float g = gate_up[2 * gid];
    float u = gate_up[2 * gid + 1];
    float sig = 1.0f / (1.0f + exp(-g));
    dst[gid] = (p.gate_beta * tanh(g / p.gate_beta) * sig) * (p.up_beta * tanh(u / p.up_beta));
}

struct WSumParams {
    int k;
    int hidden;
};

kernel void weighted_sum_batch(
    device const float *w2_all [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant WSumParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= p.hidden) return;
    float s = 0.0f;
    for (int i = 0; i < p.k; i++) {
        s = fma(weights[i], w2_all[i * p.hidden + gid], s);
    }
    out[gid] = s;
}
struct AttnParams {
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int rel_limit;
    int is_swa;
    int window;
    int pos;
    int start_pos;
    float inv_sqrt_d;
};

// 1 threadgroup (128 threads = 4 simdgroups) per head; head_dim == 128 (4 floats/lane).
kernel void bf16_attn_gated(
    device const float *q [[buffer(0)]],
    device const float *r [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device const float *rel_proj [[buffer(4)]],
    device const ushort *k_cache [[buffer(5)]],
    device const ushort *v_cache [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant AttnParams &p [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tg_scores[2048];
    threadgroup float tg_mx[4];
    threadgroup float tg_den[4];
    threadgroup float tg_v[4 * 128];

    int n_ctx = p.pos - p.start_pos + 1;
    int kv_group = p.heads / p.kv_heads;
    int kv_dim = p.kv_heads * p.head_dim;
    int kvh = (int)h / kv_group;

    device const float *qh = q + h * p.head_dim;
    device const float *rh = r + h * p.d_rel;
    float sink = sinks[h];

    // Each lane owns 4 dims of head_dim<=128 (lane*4 .. lane*4+3)
    bool active = ((int)lane * 4 < p.head_dim);
    float4 q4 = active ? *(device const float4 *)(qh + lane * 4) : float4(0.0f);

    float local_mx = 0.0f;
    for (int idx = (int)sg_id; idx < n_ctx; idx += 4) {
        int kp_pos = p.start_pos + idx;
        int slot = p.is_swa ? (kp_pos % p.window) : kp_pos;
        device const ushort *kk = k_cache + (size_t)slot * kv_dim + kvh * p.head_dim;
        float d = 0.0f;
        if (active) {
            ushort4 k4 = *(device const ushort4 *)(kk + lane * 4);
            float4 kf4 = as_type<float4>(uint4(k4) << 16);
            d = dot(q4, kf4);
        }
        float dot_val = simd_sum(d);

        if (lane == 0) {
            int dist = p.pos - kp_pos;
            float rel_bias = 0.0f;
            if (dist < p.rel_limit) {
                device const float *rp = rel_proj + dist * p.d_rel;
                for (int rd = 0; rd < p.d_rel; rd++) {
                    rel_bias = fma(rh[rd], rp[rd], rel_bias);
                }
            }
            float sc = dot_val * p.inv_sqrt_d + rel_bias - sink;
            tg_scores[idx] = sc;
            if (sc > local_mx) local_mx = sc;
        }
    }
    if (lane == 0) tg_mx[sg_id] = local_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = max(max(tg_mx[0], tg_mx[1]), max(tg_mx[2], tg_mx[3]));
    float local_den = (sg_id == 0) ? exp(0.0f - mx) : 0.0f;
    float4 acc_v = float4(0.0f);
    for (int idx = (int)sg_id; idx < n_ctx; idx += 4) {
        float prob = exp(tg_scores[idx] - mx);
        local_den += prob;
        if (active) {
            int kp_pos = p.start_pos + idx;
            int slot = p.is_swa ? (kp_pos % p.window) : kp_pos;
            device const ushort *vv = v_cache + (size_t)slot * kv_dim + kvh * p.head_dim;
            ushort4 v4 = *(device const ushort4 *)(vv + lane * 4);
            float4 vf4 = as_type<float4>(uint4(v4) << 16);
            acc_v = fma(float4(prob), vf4, acc_v);
        }
    }
    if (lane == 0) tg_den[sg_id] = local_den;
    *(threadgroup float4 *)(tg_v + sg_id * 128 + lane * 4) = acc_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0 && active) {
        float den = tg_den[0] + tg_den[1] + tg_den[2] + tg_den[3];
        float4 sum_v = *(threadgroup float4 *)(tg_v + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 128 + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 256 + lane * 4)
                     + *(threadgroup float4 *)(tg_v + 384 + lane * 4);
        float4 g4 = *(device const float4 *)(gate + h * p.head_dim + lane * 4);
        float4 sig4 = 1.0f / (1.0f + exp(-g4));
        *(device float4 *)(out + h * p.head_dim + lane * 4) = (sum_v / den) * sig4;
    }
    (void)tid;
}

struct AttnBatchParams {
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int rel_limit;
    int is_swa;
    int window;
    int base_pos;
    int n_q;
    float inv_sqrt_d;
};

// One threadgroup per (head, query). SWA context fits in tg_scores[2048].
#define FA_BODY_QKT_SOFTMAX_PV(LOAD_K_BLOCK, LOAD_V_BLOCK) do { \
    threadgroup half qtile[16][128]; \
    threadgroup half kvtile[32][128]; \
    threadgroup half *ktile = &kvtile[0][0]; \
    threadgroup float stile[2][4][64]; \
    threadgroup half ptile[2][8][32]; \
    threadgroup float otile[16][128]; \
    threadgroup float m_tg[16]; \
    threadgroup float d_tg[16]; \
    threadgroup float alpha_tg[16]; \
    int h = (int)tg_pos.x; \
    int q0 = (int)tg_pos.y * 16; \
    if (h >= p.heads || q0 >= p.n_q) return; \
    int nq = p.n_q - q0; \
    if (nq > 16) nq = 16; \
    int kv_group = p.heads / p.kv_heads; \
    int kvh = h / kv_group; \
    int tid = (int)(sg_id * 32 + lane); \
    int q_sg = (int)sg_id >> 1; \
    int d_sg = (int)sg_id & 1; \
    { \
        int qi = tid >> 3; \
        int di = (tid & 7) * 16; \
        if (qi < nq) { \
            device const float *qh = q + ((size_t)(q0 + qi) * p.heads + h) * 128 + di; \
            for (int j = 0; j < 16; j += 4) { \
                float4 qv = *(device const float4 *)(qh + j) * p.inv_sqrt_d; \
                qtile[qi][di + j + 0] = half(qv.x); \
                qtile[qi][di + j + 1] = half(qv.y); \
                qtile[qi][di + j + 2] = half(qv.z); \
                qtile[qi][di + j + 3] = half(qv.w); \
            } \
        } else { \
            for (int j = 0; j < 16; j++) qtile[qi][di + j] = 0.0h; \
        } \
        for (int j = 0; j < 16; j++) otile[qi][di + j] = 0.0f; \
        if (tid < 16) { m_tg[tid] = 0.0f; d_tg[tid] = 1.0f; } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    int pos_first = p.base_pos + q0; \
    int pos_last = p.base_pos + q0 + nq - 1; \
    int k_start = (p.is_swa && pos_first + 1 > p.window) ? (pos_first + 1 - p.window) : 0; \
    int k_end = pos_last + 1; \
    for (int k0 = k_start; k0 < k_end; k0 += 32) { \
        int nk = k_end - k0; \
        if (nk > 32) nk = 32; \
        LOAD_K_BLOCK; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        { \
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8>(0.0f); \
            for (int kd = 0; kd < 128; kd += 8) { \
                simdgroup_half8x8 ma, mb0, mb1; \
                simdgroup_load(ma, &qtile[q_sg * 8][kd], 128, 0, false); \
                simdgroup_load(mb0, ktile + kd * 32 + d_sg * 16 + 0, 32, 0, false); \
                simdgroup_load(mb1, ktile + kd * 32 + d_sg * 16 + 8, 32, 0, false); \
                simdgroup_multiply_accumulate(s0, ma, mb0, s0); \
                simdgroup_multiply_accumulate(s1, ma, mb1, s1); \
            } \
            simdgroup_store(s0, stile[q_sg][d_sg * 2 + 0], 8, 0, false); \
            simdgroup_store(s1, stile[q_sg][d_sg * 2 + 1], 8, 0, false); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int q_loc = 0; q_loc < 4; q_loc++) { \
            int qi = (int)sg_id * 4 + q_loc; \
            if (qi < nq) { \
                int q_pos = p.base_pos + q0 + qi; \
                int q_start = (p.is_swa && q_pos + 1 > p.window) ? (q_pos + 1 - p.window) : 0; \
                int kp_pos = k0 + (int)lane; \
                bool valid_k = ((int)lane < nk) && (kp_pos >= q_start) && (kp_pos <= q_pos); \
                float sc = -1e30f; \
                if (valid_k) { \
                    sc = stile[qi >> 3][(int)lane >> 3][(qi & 7) * 8 + ((int)lane & 7)]; \
                    int dist = q_pos - kp_pos; \
                    float rel_bias = 0.0f; \
                    if (dist < p.rel_limit) { \
                        device const float *rh = r + ((size_t)(q0 + qi) * p.heads + h) * p.d_rel; \
                        device const float *rp = rel_proj + dist * p.d_rel; \
                        for (int rd = 0; rd < p.d_rel; rd++) rel_bias = fma(rh[rd], rp[rd], rel_bias); \
                    } \
                    sc = sc + rel_bias - sinks[(size_t)(q0 + qi) * p.heads + h]; \
                } \
                float row_mx = simd_max(sc); \
                float m_old = m_tg[qi]; \
                float m_new = max(m_old, row_mx); \
                float alpha = exp(m_old - m_new); \
                float p_val = valid_k ? exp(sc - m_new) : 0.0f; \
                float row_sum = simd_sum(p_val); \
                if (lane == 0) { \
                    m_tg[qi] = m_new; \
                    d_tg[qi] = d_tg[qi] * alpha + row_sum; \
                    alpha_tg[qi] = alpha; \
                } \
                ptile[qi >> 3][qi & 7][lane] = half(p_val); \
            } else { \
                if (lane == 0) alpha_tg[qi] = 1.0f; \
                ptile[qi >> 3][qi & 7][lane] = 0.0h; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        LOAD_V_BLOCK; \
        { \
            int qi = tid >> 3; \
            int di = (tid & 7) * 16; \
            float a = alpha_tg[qi]; \
            if (a != 1.0f) { \
                for (int j = 0; j < 16; j += 4) { \
                    *(threadgroup float4 *)(&otile[qi][di + j]) *= a; \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        { \
            simdgroup_half8x8 ma0, ma1, ma2, ma3; \
            simdgroup_load(ma0, &ptile[q_sg][0][0], 32, 0, false); \
            simdgroup_load(ma1, &ptile[q_sg][0][8], 32, 0, false); \
            simdgroup_load(ma2, &ptile[q_sg][0][16], 32, 0, false); \
            simdgroup_load(ma3, &ptile[q_sg][0][24], 32, 0, false); \
            for (int dp = 0; dp < 8; dp++) { \
                int d_col = d_sg * 64 + dp * 8; \
                simdgroup_float8x8 o_acc; \
                simdgroup_half8x8 mb; \
                simdgroup_load(o_acc, &otile[q_sg * 8][d_col], 128, 0, false); \
                simdgroup_load(mb, &kvtile[0][d_col], 128, 0, false); \
                simdgroup_multiply_accumulate(o_acc, ma0, mb, o_acc); \
                simdgroup_load(mb, &kvtile[8][d_col], 128, 0, false); \
                simdgroup_multiply_accumulate(o_acc, ma1, mb, o_acc); \
                simdgroup_load(mb, &kvtile[16][d_col], 128, 0, false); \
                simdgroup_multiply_accumulate(o_acc, ma2, mb, o_acc); \
                simdgroup_load(mb, &kvtile[24][d_col], 128, 0, false); \
                simdgroup_multiply_accumulate(o_acc, ma3, mb, o_acc); \
                simdgroup_store(o_acc, &otile[q_sg * 8][d_col], 128, 0, false); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    { \
        int qi = tid >> 3; \
        int di = (tid & 7) * 16; \
        if (qi < nq) { \
            float inv_d = 1.0f / d_tg[qi]; \
            device const float *gh = gate + ((size_t)(q0 + qi) * p.heads + h) * 128 + di; \
            device float *oh = out + ((size_t)(q0 + qi) * p.heads + h) * 128 + di; \
            for (int j = 0; j < 16; j += 4) { \
                float4 ov = float4(otile[qi][di+j], otile[qi][di+j+1], otile[qi][di+j+2], otile[qi][di+j+3]) * inv_d; \
                float4 g4 = *(device const float4 *)(gh + j); \
                *(device float4 *)(oh + j) = ov / (1.0f + exp(-g4)); \
            } \
        } \
    } \
} while (0)

kernel void bf16_attn_batch(
    device const float *q [[buffer(0)]],
    device const float *r [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device const float *rel_proj [[buffer(4)]],
    device const ushort *k_cache [[buffer(5)]],
    device const ushort *v_cache [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant AttnBatchParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int kv_dim = p.kv_heads * 128;
    FA_BODY_QKT_SOFTMAX_PV(
        {
            int ki = tid >> 2;
            int di = (tid & 3) * 32;
            if (ki < nk) {
                int kp_pos = k0 + ki;
                int slot = p.is_swa ? (kp_pos % p.window) : kp_pos;
                device const ushort *kk = k_cache + (size_t)slot * kv_dim + kvh * 128 + di;
                for (int j = 0; j < 32; j += 4) {
                    ushort4 k4 = *(device const ushort4 *)(kk + j);
                    float4 kf = as_type<float4>(uint4(k4) << 16);
                    ktile[(di + j + 0) * 32 + ki] = half(kf.x);
                    ktile[(di + j + 1) * 32 + ki] = half(kf.y);
                    ktile[(di + j + 2) * 32 + ki] = half(kf.z);
                    ktile[(di + j + 3) * 32 + ki] = half(kf.w);
                }
            } else {
                for (int j = 0; j < 32; j++) ktile[(di + j) * 32 + ki] = 0.0h;
            }
        },
        {
            int ki = tid >> 2;
            int di = (tid & 3) * 32;
            if (ki < nk) {
                int kp_pos = k0 + ki;
                int slot = p.is_swa ? (kp_pos % p.window) : kp_pos;
                device const ushort *vv = v_cache + (size_t)slot * kv_dim + kvh * 128 + di;
                for (int j = 0; j < 32; j += 4) {
                    ushort4 v4 = *(device const ushort4 *)(vv + j);
                    float4 vf = as_type<float4>(uint4(v4) << 16);
                    *(threadgroup half4 *)(&kvtile[ki][di + j]) = half4(vf);
                }
            } else {
                for (int j = 0; j < 32; j += 4) *(threadgroup half4 *)(&kvtile[ki][di + j]) = half4(0.0h);
            }
        }
    );
}

// Q4_0 KV, FlashAttention-2 tiled, online softmax, head_dim == 128.
kernel void q4_attn_batch(
    device const float *q [[buffer(0)]],
    device const float *r [[buffer(1)]],
    device const float *sinks [[buffer(2)]],
    device const float *gate [[buffer(3)]],
    device const float *rel_proj [[buffer(4)]],
    device const uchar *k_cache [[buffer(5)]],
    device const uchar *v_cache [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant AttnBatchParams &p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int head_bytes = 4 * 18;
    int kv_stride = p.kv_heads * head_bytes;
    FA_BODY_QKT_SOFTMAX_PV(
        {
            int ki = tid >> 2;
            int blk = tid & 3;
            int di = blk * 32;
            if (ki < nk) {
                int kp_pos = k0 + ki;
                device const uchar *kb = k_cache + (size_t)kp_pos * kv_stride + (size_t)kvh * head_bytes + (size_t)blk * 18;
                half khd = *(device const half *)kb;
                device const ushort *ks = (device const ushort *)(kb + 2);
                for (int j = 0; j < 8; j++) {
                    ushort w = ks[j];
                    uchar q0b = uchar(w & 0xFF);
                    uchar q1b = uchar(w >> 8);
                    ktile[(di + j * 2 + 0) * 32 + ki] = half(int(q0b & 15) - 8) * khd;
                    ktile[(di + j * 2 + 1) * 32 + ki] = half(int(q1b & 15) - 8) * khd;
                    ktile[(di + 16 + j * 2 + 0) * 32 + ki] = half(int(q0b >> 4) - 8) * khd;
                    ktile[(di + 16 + j * 2 + 1) * 32 + ki] = half(int(q1b >> 4) - 8) * khd;
                }
            } else {
                for (int j = 0; j < 32; j++) ktile[(di + j) * 32 + ki] = 0.0h;
            }
        },
        {
            int ki = tid >> 2;
            int blk = tid & 3;
            int di = blk * 32;
            if (ki < nk) {
                int kp_pos = k0 + ki;
                device const uchar *vb = v_cache + (size_t)kp_pos * kv_stride + (size_t)kvh * head_bytes + (size_t)blk * 18;
                half vhd = *(device const half *)vb;
                device const ushort *vs = (device const ushort *)(vb + 2);
                for (int j = 0; j < 8; j += 2) {
                    ushort w0 = vs[j];
                    ushort w1 = vs[j + 1];
                    uchar q0a = uchar(w0 & 0xFF);
                    uchar q1a = uchar(w0 >> 8);
                    uchar q0b = uchar(w1 & 0xFF);
                    uchar q1b = uchar(w1 >> 8);
                    *(threadgroup half4 *)(&kvtile[ki][di + j * 2]) = half4(
                        int(q0a & 15) - 8, int(q1a & 15) - 8,
                        int(q0b & 15) - 8, int(q1b & 15) - 8) * vhd;
                    *(threadgroup half4 *)(&kvtile[ki][di + 16 + j * 2]) = half4(
                        int(q0a >> 4) - 8, int(q1a >> 4) - 8,
                        int(q0b >> 4) - 8, int(q1b >> 4) - 8) * vhd;
                }
            } else {
                for (int j = 0; j < 32; j += 4) *(threadgroup half4 *)(&kvtile[ki][di + j]) = half4(0.0h);
            }
        }
    );
}

)MSL";

static id<MTLComputePipelineState> make_pipeline(id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (err) {
        NSLog(@"Metal pipeline %@ error: %@", name, err);
        return nil;
    }
    return pso;
}

int metal_init(const float *fp8_lut, const float *e2m1_lut, const float *ue8m0_lut) {
    if (g_dev != nil) return 1;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 0;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) { g_dev = nil; return 0; }

        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        NSString *fullSrc = kMetalSource;
        if (g_metal_ggml_src) {
            NSString *hdr = @R"MSL(
struct GPUExpertDesc {
    uint64_t w13_raw;
    uint64_t w13_sc;
    uint64_t w2_raw;
    uint64_t w2_sc;
    float w13_gs;
    float w2_gs;
};
)MSL";
            fullSrc = [[kMetalSource stringByAppendingString:hdr] stringByAppendingString:g_metal_ggml_src];
        }
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:fullSrc options:opts error:&err];
        if (!lib) {
            NSLog(@"Metal shader compile error: %@", err);
            g_dev = nil;
            return 0;
        }
        g_p_f32 = make_pipeline(lib, @"f32_matvec");
        g_p_bf16 = make_pipeline(lib, @"bf16_matvec");
        g_p_nvfp4 = make_pipeline(lib, @"nvfp4_matvec");
        g_p_nvfp4_moe = make_pipeline(lib, @"nvfp4_moe_matvec");
        g_p_mxfp8 = make_pipeline(lib, @"mxfp8_matvec");
        g_p_q8_0 = make_pipeline(lib, @"q8_0_matvec");
        g_p_q8_0_gemm = make_pipeline(lib, @"q8_0_gemm");
        g_p_q8_0_gemm_mm = make_pipeline(lib, @"q8_0_gemm_mm");
        g_p_q8_0_gemm_slice = make_pipeline(lib, @"q8_0_gemm_slice");
        g_p_q8_0_multi = make_pipeline(lib, @"q8_0_mat_multi");
        g_p_bf16_multi = make_pipeline(lib, @"bf16_mat_multi");
        g_p_nvfp4_multi = make_pipeline(lib, @"nvfp4_mat_multi");
        g_p_nvfp4_qmv = make_pipeline(lib, @"nvfp4_qmv_mma");
        g_p_situ = make_pipeline(lib, @"situ_batch");
        g_p_situ_ind = make_pipeline(lib, @"situ_batch_ind");
        g_p_wsum = make_pipeline(lib, @"weighted_sum_batch");
        g_p_attn = make_pipeline(lib, @"bf16_attn_gated");
        g_p_q4_attn_batch = make_pipeline(lib, @"q4_attn_batch");
        g_p_bf16_attn_batch = make_pipeline(lib, @"bf16_attn_batch");
        if (g_metal_ggml_src) {
            g_p_ggml_ind[16] = make_pipeline(lib, @"iq2_xxs_moe_indirect");
            g_p_ggml_ind[17] = make_pipeline(lib, @"iq2_xs_moe_indirect");
            g_p_ggml_ind[19] = make_pipeline(lib, @"iq1_s_moe_indirect");
            g_p_ggml_ind[22] = make_pipeline(lib, @"iq2_s_moe_indirect");
            g_p_ggml_ind[40] = make_pipeline(lib, @"ggml_nvfp4_moe_indirect");
            g_p_ggml_ind[42] = make_pipeline(lib, @"q2_0_moe_indirect");
            g_p_ggml_multi[16] = make_pipeline(lib, @"iq2_xxs_mat_multi");
            g_p_iq2_xxs_multi_id = make_pipeline(lib, @"iq2_xxs_mat_multi_id");
            g_p_iq1_s_multi_id = make_pipeline(lib, @"iq1_s_mat_multi_id");
            g_p_q2_0_multi_id = make_pipeline(lib, @"q2_0_mat_multi_id");
            g_p_iq1_s_row = make_pipeline(lib, @"iq1_s_row_id");
            g_p_q2_0_row = make_pipeline(lib, @"q2_0_row_id");
            g_p_iq1_s_l4 = make_pipeline(lib, @"iq1_s_l4_id");
            g_p_q2_0_l4 = make_pipeline(lib, @"q2_0_l4_id");
            g_p_iq1_s_multi_id_1r = make_pipeline(lib, @"iq1_s_mat_multi_id_1r");
            g_p_iq1_s_mm8 = make_pipeline(lib, @"iq1_s_mm8_id");
            g_p_iq1_s_mm32 = make_pipeline(lib, @"iq1_s_mm32_id");
            g_p_q2_0_mm32 = make_pipeline(lib, @"q2_0_mm32_id");
            g_p_ggml_mm32[16] = make_pipeline(lib, @"iq2_xxs_mm32_id");
            g_p_ggml_mm64[16] = make_pipeline(lib, @"iq2_xxs_mm64_id");
            g_p_ggml_mm64[19] = make_pipeline(lib, @"iq1_s_mm64_id");
            g_p_ggml_mm64[40] = make_pipeline(lib, @"ggml_nvfp4_mm64_id");
            g_p_ggml_mm64[42] = make_pipeline(lib, @"q2_0_mm64_id");
            g_p_ggml_mm32[17] = make_pipeline(lib, @"iq2_xs_mm32_id");
            g_p_ggml_mm32[19] = g_p_iq1_s_mm32;
            g_p_ggml_mm32[22] = make_pipeline(lib, @"iq2_s_mm32_id");
            g_p_ggml_mm32[40] = make_pipeline(lib, @"ggml_nvfp4_mm32_id");
            g_p_ggml_mm32[42] = g_p_q2_0_mm32;
            g_p_moe_reduce = make_pipeline(lib, @"gguf_moe_reduce");
            g_p_q2_0_multi_id_1r = make_pipeline(lib, @"q2_0_mat_multi_id_1r");
            g_p_ggml_multi[17] = make_pipeline(lib, @"iq2_xs_mat_multi");
            g_p_ggml_multi[19] = make_pipeline(lib, @"iq1_s_mat_multi");
            g_p_ggml_multi[22] = make_pipeline(lib, @"iq2_s_mat_multi");
            g_p_ggml_multi[40] = make_pipeline(lib, @"ggml_nvfp4_mat_multi");
            g_p_ggml_multi[42] = make_pipeline(lib, @"q2_0_mat_multi");
        }
        if (!g_p_f32 || !g_p_bf16 || !g_p_nvfp4 || !g_p_nvfp4_moe || !g_p_mxfp8 || !g_p_q8_0 || !g_p_q8_0_multi || !g_p_bf16_multi || !g_p_nvfp4_multi || !g_p_situ || !g_p_wsum || !g_p_attn || !g_p_q4_attn_batch || !g_p_bf16_attn_batch) {
            g_dev = nil;
            return 0;
        }
        g_fp8_lut = [g_dev newBufferWithBytes:fp8_lut length:256 * sizeof(float) options:MTLResourceStorageModeShared];
        g_e2m1_lut = [g_dev newBufferWithBytes:e2m1_lut length:16 * sizeof(float) options:MTLResourceStorageModeShared];
        g_ue8m0_lut = [g_dev newBufferWithBytes:ue8m0_lut length:256 * sizeof(float) options:MTLResourceStorageModeShared];
        g_io_cap = 8 * 1024 * 1024;
        g_io_buf = [g_dev newBufferWithLength:g_io_cap options:MTLResourceStorageModeShared];
        return 1;
    }
}

void *metal_alloc_buf(size_t size, void **out_contents) {
    if (!g_dev) return NULL;
    size_t alloc_size = size < 16 ? 16 : size;
    @autoreleasepool {
        id<MTLBuffer> buf = [g_dev newBufferWithLength:alloc_size options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        *out_contents = [buf contents];
        return (__bridge_retained void *)buf;
    }
}

void metal_free_buf(void *buf_handle) {
    if (!buf_handle) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buf_handle;
        (void)buf;
    }
}

static size_t align256(size_t n) {
    return (n + 255) & ~(size_t)255;
}

typedef struct {
    int rows;
    int cols;
    float global_scale;
} HostMatParams;

typedef struct {
    int total;
    float gate_beta;
    float up_beta;
} HostSituParams;

typedef struct {
    int k;
    int hidden;
} HostWSumParams;

static void encode_matvec_off(id<MTLComputeCommandEncoder> enc,
                              void *raw_h, size_t raw_off,
                              void *scale_h, size_t sc_off,
                              id<MTLBuffer> x_buf, size_t x_off,
                              id<MTLBuffer> out_buf, size_t out_off,
                              int rows, int cols, int kind, float gs) {
    id<MTLBuffer> raw_b = (__bridge id<MTLBuffer>)raw_h;
    HostMatParams mp = {rows, cols, gs};
    MTLSize tg = MTLSizeMake(128, 1, 1);
    MTLSize grid = MTLSizeMake((NSUInteger)((rows + 7) / 8), 1, 1);

    if (kind == 0) {
        [enc setComputePipelineState:g_p_f32];
        [enc setBuffer:raw_b offset:raw_off atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:out_buf offset:out_off atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    } else if (kind == 1) {
        [enc setComputePipelineState:g_p_bf16];
        [enc setBuffer:raw_b offset:raw_off atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:out_buf offset:out_off atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    } else if (kind == 2) {
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)scale_h;
        [enc setComputePipelineState:g_p_nvfp4];
        [enc setBuffer:raw_b offset:raw_off atIndex:0];
        [enc setBuffer:sc_b offset:sc_off atIndex:1];
        [enc setBuffer:x_buf offset:x_off atIndex:2];
        [enc setBuffer:out_buf offset:out_off atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        [enc setBuffer:g_fp8_lut offset:0 atIndex:5];
        [enc setBuffer:g_e2m1_lut offset:0 atIndex:6];
    } else if (kind == 4) {
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)scale_h;
        [enc setComputePipelineState:g_p_q8_0];
        [enc setBuffer:raw_b offset:raw_off atIndex:0];
        [enc setBuffer:sc_b offset:sc_off atIndex:1];
        [enc setBuffer:x_buf offset:x_off atIndex:2];
        [enc setBuffer:out_buf offset:out_off atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
    } else {
        id<MTLBuffer> sc_b = (__bridge id<MTLBuffer>)scale_h;
        [enc setComputePipelineState:g_p_mxfp8];
        [enc setBuffer:raw_b offset:raw_off atIndex:0];
        [enc setBuffer:sc_b offset:sc_off atIndex:1];
        [enc setBuffer:x_buf offset:x_off atIndex:2];
        [enc setBuffer:out_buf offset:out_off atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        [enc setBuffer:g_fp8_lut offset:0 atIndex:5];
        [enc setBuffer:g_ue8m0_lut offset:0 atIndex:6];
    }
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static void encode_matvec(id<MTLComputeCommandEncoder> enc,
                          void *raw_h, void *scale_h,
                          id<MTLBuffer> x_buf, size_t x_off,
                          id<MTLBuffer> out_buf, size_t out_off,
                          int rows, int cols, int kind, float gs) {
    encode_matvec_off(enc, raw_h, 0, scale_h, 0, x_buf, x_off, out_buf, out_off, rows, cols, kind, gs);
}

int metal_run_batch(const MetalMatJob *jobs, int n_jobs) {
    if (!g_dev || n_jobs <= 0 || n_jobs > 32) return 0;
    uint8_t *io = (uint8_t *)[g_io_buf contents];
    size_t off = 0;
    size_t x_offs[32];
    size_t out_offs[32];

    for (int i = 0; i < n_jobs; i++) {
        // Deduplicate identical x pointers (e.g. WQ, GateAttn, WR, SinkProj share normQ!).
        int reused = -1;
        for (int j = 0; j < i; j++) {
            if (jobs[j].x == jobs[i].x && jobs[j].cols == jobs[i].cols) {
                reused = j;
                break;
            }
        }
        if (reused >= 0) {
            x_offs[i] = x_offs[reused];
        } else {
            size_t xb = (size_t)jobs[i].cols * sizeof(float);
            if (off + xb > g_io_cap) return 0;
            x_offs[i] = off;
            memcpy(io + off, jobs[i].x, xb);
            off = align256(off + xb);
        }
        size_t ob = (size_t)jobs[i].rows * sizeof(float);
        if (off + ob > g_io_cap) return 0;
        out_offs[i] = off;
        off = align256(off + ob);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = (n_jobs > 1)
            ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cmd computeCommandEncoder];
        for (int i = 0; i < n_jobs; i++) {
            encode_matvec(enc, jobs[i].raw_buf, jobs[i].scale_buf,
                          g_io_buf, x_offs[i], g_io_buf, out_offs[i],
                          jobs[i].rows, jobs[i].cols, jobs[i].kind, jobs[i].global_scale);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    for (int i = 0; i < n_jobs; i++) {
        memcpy(jobs[i].out, io + out_offs[i], (size_t)jobs[i].rows * sizeof(float));
    }
    return 1;
}

typedef struct { int rows; int cols; int nb; } HostMultiMatParams;

int metal_run_mat_multi(void *raw_buf, void *scale_buf, int rows, int cols, int kind, float gs,
                        const float **xs, float **outs, int n_batch) {
    (void)gs;
    if (!g_dev || n_batch <= 0 || n_batch > 8) return 0;
    if (kind != 4 && !(kind == 1 && (cols & 3) == 0)) return 0;
    size_t xb = (size_t)n_batch * cols * sizeof(float);
    size_t ob = (size_t)n_batch * rows * sizeof(float);
    size_t x_off = 0;
    size_t out_off = align256(xb);
    if (out_off + ob > g_io_cap) return 0;

    uint8_t *io = (uint8_t *)[g_io_buf contents];
    for (int bi = 0; bi < n_batch; bi++) {
        memcpy(io + x_off + (size_t)bi * cols * sizeof(float), xs[bi], (size_t)cols * sizeof(float));
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLBuffer> rb = (__bridge id<MTLBuffer>)raw_buf;
        HostMultiMatParams mp = {rows, cols, n_batch};
        if (kind == 4) {
            id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scale_buf;
            [enc setComputePipelineState:g_p_q8_0_multi];
            [enc setBuffer:rb offset:0 atIndex:0];
            [enc setBuffer:sb offset:0 atIndex:1];
            [enc setBuffer:g_io_buf offset:x_off atIndex:2];
            [enc setBuffer:g_io_buf offset:out_off atIndex:3];
            [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        } else {
            [enc setComputePipelineState:g_p_bf16_multi];
            [enc setBuffer:rb offset:0 atIndex:0];
            [enc setBuffer:g_io_buf offset:x_off atIndex:1];
            [enc setBuffer:g_io_buf offset:out_off atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        }
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 7) / 8), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
    for (int bi = 0; bi < n_batch; bi++) {
        memcpy(outs[bi], io + out_off + (size_t)bi * rows * sizeof(float), (size_t)rows * sizeof(float));
    }
    return 1;
}

typedef struct { int rows; int cols; int nb; float gs; } HostMultiNVFP4Params;

int metal_run_moe_verify(const MetalVerifyExpert *experts, int n_exp,
                         const float **xs, float **outs, int n_tok,
                         int hidden, int inter, float gate_beta, float up_beta) {
    if (!g_dev || n_exp <= 0 || n_tok <= 0 || n_tok > 8) return 0;
    for (int i = 0; i < n_exp; i++) {
        if (experts[i].kind != 2 || experts[i].nb <= 0 || experts[i].nb > 8) return 0;
    }
    uint8_t *io = (uint8_t *)[g_io_buf contents];
    size_t off = 0;
    size_t x_offs[64], w13_offs[64], act_offs[64], w2_offs[64];
    int total_act = 0;
    for (int i = 0; i < n_exp; i++) {
        int nb = experts[i].nb;
        x_offs[i] = off;
        for (int bi = 0; bi < nb; bi++) {
            memcpy(io + off + (size_t)bi * hidden * sizeof(float), xs[experts[i].tok_idx[bi]], (size_t)hidden * sizeof(float));
        }
        off = align256(off + (size_t)nb * hidden * sizeof(float));

        w13_offs[i] = off;
        off = align256(off + (size_t)nb * 2 * inter * sizeof(float));

        act_offs[i] = off;
        off = align256(off + (size_t)nb * inter * sizeof(float));

        w2_offs[i] = off;
        off = align256(off + (size_t)nb * hidden * sizeof(float));
        total_act += nb;
        if (off > g_io_cap) return 0;
    }
    (void)total_act;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (int i = 0; i < n_exp; i++) {
            int nb = experts[i].nb;
            HostMultiNVFP4Params mp13 = {2 * inter, hidden, nb, experts[i].w13_gs};
            [enc setComputePipelineState:g_p_nvfp4_multi];
            [enc setBuffer:(__bridge id<MTLBuffer>)experts[i].w13_raw offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)experts[i].w13_scale offset:0 atIndex:1];
            [enc setBuffer:g_io_buf offset:x_offs[i] atIndex:2];
            [enc setBuffer:g_io_buf offset:w13_offs[i] atIndex:3];
            [enc setBytes:&mp13 length:sizeof(mp13) atIndex:4];
            [enc setBuffer:g_fp8_lut offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            HostSituParams sp = {nb * inter, gate_beta, up_beta};
            [enc setComputePipelineState:g_p_situ];
            [enc setBuffer:g_io_buf offset:w13_offs[i] atIndex:0];
            [enc setBuffer:g_io_buf offset:act_offs[i] atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((nb * inter + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            HostMultiNVFP4Params mp2 = {hidden, inter, nb, experts[i].w2_gs};
            [enc setComputePipelineState:g_p_nvfp4_multi];
            [enc setBuffer:(__bridge id<MTLBuffer>)experts[i].w2_raw offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)experts[i].w2_scale offset:0 atIndex:1];
            [enc setBuffer:g_io_buf offset:act_offs[i] atIndex:2];
            [enc setBuffer:g_io_buf offset:w2_offs[i] atIndex:3];
            [enc setBytes:&mp2 length:sizeof(mp2) atIndex:4];
            [enc setBuffer:g_fp8_lut offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    for (int t = 0; t < n_tok; t++) {
        memset(outs[t], 0, (size_t)hidden * sizeof(float));
    }
    for (int i = 0; i < n_exp; i++) {
        int nb = experts[i].nb;
        for (int bi = 0; bi < nb; bi++) {
            float wt = experts[i].wt[bi];
            float *dst = outs[experts[i].tok_idx[bi]];
            const float *src = (const float *)(io + w2_offs[i] + (size_t)bi * hidden * sizeof(float));
            for (int d = 0; d < hidden; d++) {
                dst[d] += wt * src[d];
            }
        }
    }
    return 1;
}

static int ensure_gguf_scratch(size_t need);

typedef struct {
    uint64_t raw;
    uint64_t scales;
    uint64_t x;
    uint64_t out;
    int nb;
    int rows;
    int cols;
    float gs;
} NVFP4MultiDesc;

int metal_run_moe_nvfp4(const MetalNVFP4Expert *experts, int n_exp,
                        const float **xs, float **outs, int n_tok,
                        int hidden, int inter, float gate_beta, float up_beta,
                        const int *tok_pos, const float *tok_wt, int k) {
    (void)tok_pos; (void)tok_wt; (void)k;
    if (!g_dev || !g_p_nvfp4_qmv || !g_p_situ) return 0;
    if (!experts || n_exp <= 0 || n_exp > 128 || n_tok <= 0 || n_tok > 1024) return 0;
    if (hidden <= 0 || inter <= 0 || hidden > 4096 || inter > 4096) return 0;
    if ((hidden & 127) || (inter & 127)) return 0;
    typedef struct { int exp, bi0, nb; } Tile;
    int ntiles = 0;
    for (int i = 0; i < n_exp; i++) {
        if (experts[i].nb <= 0 || experts[i].nb > METAL_GGUF_NB_MAX) return 0;
        if (!experts[i].w13_raw || !experts[i].w13_scale || !experts[i].w2_raw || !experts[i].w2_scale) return 0;
        ntiles += (experts[i].nb + 7) / 8;
    }
    if (ntiles <= 0) return 0;
    Tile *tiles = (Tile *)calloc((size_t)ntiles, sizeof(Tile));
    if (!tiles) return 0;
    int sum_nb = 0;
    int ti = 0;
    for (int i = 0; i < n_exp; i++) {
        for (int bi0 = 0; bi0 < experts[i].nb; bi0 += 8) {
            int nb = experts[i].nb - bi0;
            if (nb > 8) nb = 8;
            tiles[ti].exp = i;
            tiles[ti].bi0 = bi0;
            tiles[ti].nb = nb;
            ti++;
            sum_nb += nb;
        }
    }
    size_t desc_bytes = (size_t)ntiles * sizeof(NVFP4MultiDesc);
    size_t x_off = align256(desc_bytes * 2);
    size_t w13_off = align256(x_off + (size_t)sum_nb * (size_t)hidden * sizeof(float));
    size_t act_off = align256(w13_off + (size_t)sum_nb * (size_t)(2 * inter) * sizeof(float));
    size_t w2_off = align256(act_off + (size_t)sum_nb * (size_t)inter * sizeof(float));
    size_t need = w2_off + (size_t)sum_nb * (size_t)hidden * sizeof(float);
    if (!ensure_gguf_scratch(need)) { free(tiles); return 0; }
    uint8_t *io = (uint8_t *)[g_gguf_scratch contents];
    uint64_t base = [g_gguf_scratch gpuAddress];
    NVFP4MultiDesc *d13 = (NVFP4MultiDesc *)io;
    NVFP4MultiDesc *d2 = (NVFP4MultiDesc *)(io + desc_bytes);
    size_t xo = x_off, wo = w13_off, ao = act_off, yo = w2_off;
    for (int n = 0; n < ntiles; n++) {
        Tile *t = &tiles[n];
        const MetalNVFP4Expert *e = &experts[t->exp];
        for (int bi = 0; bi < t->nb; bi++) {
            memcpy(io + xo + (size_t)bi * (size_t)hidden * sizeof(float),
                   xs[e->tok_idx[t->bi0 + bi]], (size_t)hidden * sizeof(float));
        }
        id<MTLBuffer> b13 = (__bridge id<MTLBuffer>)e->w13_raw;
        id<MTLBuffer> s13 = (__bridge id<MTLBuffer>)e->w13_scale;
        id<MTLBuffer> b2 = (__bridge id<MTLBuffer>)e->w2_raw;
        id<MTLBuffer> s2 = (__bridge id<MTLBuffer>)e->w2_scale;
        d13[n].raw = [b13 gpuAddress];
        d13[n].scales = [s13 gpuAddress];
        d13[n].x = base + xo;
        d13[n].out = base + wo;
        d13[n].nb = t->nb;
        d13[n].rows = 2 * inter;
        d13[n].cols = hidden;
        d13[n].gs = e->w13_gs;
        d2[n].raw = [b2 gpuAddress];
        d2[n].scales = [s2 gpuAddress];
        d2[n].x = base + ao;
        d2[n].out = base + yo;
        d2[n].nb = t->nb;
        d2[n].rows = hidden;
        d2[n].cols = inter;
        d2[n].gs = e->w2_gs;
        xo += (size_t)t->nb * (size_t)hidden * sizeof(float);
        wo += (size_t)t->nb * (size_t)(2 * inter) * sizeof(float);
        ao += (size_t)t->nb * (size_t)inter * sizeof(float);
        yo += (size_t)t->nb * (size_t)hidden * sizeof(float);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (int i = 0; i < n_exp; i++) {
            [enc useResource:(__bridge id<MTLBuffer>)experts[i].w13_raw usage:MTLResourceUsageRead];
            [enc useResource:(__bridge id<MTLBuffer>)experts[i].w13_scale usage:MTLResourceUsageRead];
            [enc useResource:(__bridge id<MTLBuffer>)experts[i].w2_raw usage:MTLResourceUsageRead];
            [enc useResource:(__bridge id<MTLBuffer>)experts[i].w2_scale usage:MTLResourceUsageRead];
        }
        [enc setComputePipelineState:g_p_nvfp4_qmv];
        [enc setBuffer:g_gguf_scratch offset:0 atIndex:0];
        [enc setBuffer:g_fp8_lut offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), (NSUInteger)ntiles, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        HostSituParams sp = {sum_nb * inter, gate_beta, up_beta};
        [enc setComputePipelineState:g_p_situ];
        [enc setBuffer:g_gguf_scratch offset:w13_off atIndex:0];
        [enc setBuffer:g_gguf_scratch offset:act_off atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((sum_nb * inter + 127) / 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:g_p_nvfp4_qmv];
        [enc setBuffer:g_gguf_scratch offset:desc_bytes atIndex:0];
        [enc setBuffer:g_fp8_lut offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), (NSUInteger)ntiles, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) { free(tiles); return 0; }
    }
    for (int t = 0; t < n_tok; t++) memset(outs[t], 0, (size_t)hidden * sizeof(float));
    yo = w2_off;
    for (int n = 0; n < ntiles; n++) {
        Tile *t = &tiles[n];
        const MetalNVFP4Expert *e = &experts[t->exp];
        for (int bi = 0; bi < t->nb; bi++) {
            float *dst = outs[e->tok_idx[t->bi0 + bi]];
            const float *src = (const float *)(io + yo + (size_t)bi * (size_t)hidden * sizeof(float));
            float wt = e->wt[t->bi0 + bi];
            for (int d = 0; d < hidden; d++) dst[d] = fmaf(wt, src[d], dst[d]);
        }
        yo += (size_t)t->nb * (size_t)hidden * sizeof(float);
    }
    free(tiles);
    return 1;
}

typedef struct {
    int rows;
    int cols;
    int shared_x;
    float gs[8];
} HostMoe8Params;

int metal_run_moe_batch(const MetalMoEExpert *experts, int k,
                        const float *x, const float *weights, float *out,
                        int hidden, int inter, float gate_beta, float up_beta) {
    if (!g_dev || k <= 0 || k > 8) return 0;
    uint8_t *io = (uint8_t *)[g_io_buf contents];
    size_t off = 0;

    size_t x_off = off;
    memcpy(io + x_off, x, (size_t)hidden * sizeof(float));
    off = align256(off + (size_t)hidden * sizeof(float));

    size_t wt_off = off;
    memcpy(io + wt_off, weights, (size_t)k * sizeof(float));
    off = align256(off + (size_t)k * sizeof(float));

    size_t w13_off = off;
    size_t w13_stride = (size_t)(2 * inter) * sizeof(float);
    off = align256(off + (size_t)k * w13_stride);

    size_t act_off = off;
    size_t act_stride = (size_t)inter * sizeof(float);
    off = align256(off + (size_t)k * act_stride);

    size_t w2_off = off;
    size_t w2_stride = (size_t)hidden * sizeof(float);
    off = align256(off + (size_t)k * w2_stride);

    size_t out_off = off;
    off = align256(off + (size_t)hidden * sizeof(float));
    if (off > g_io_cap) return 0;

typedef struct {
    uint64_t w13_raw;
    uint64_t w13_sc;
    uint64_t w2_raw;
    uint64_t w2_sc;
    float w13_gs;
    float w2_gs;
} HostGGMLExpertDesc;

typedef struct {
    int rows;
    int cols;
    int is_w2;
    int split_gate_up;
} HostGGMLMoeIndParams;

    int is_ggml = (experts[0].kind == 5 && hidden <= 2304 && inter <= 2304);
    int is_nvfp4 = (experts[0].kind == 2 && hidden <= 2304 && inter <= 2304);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        if (is_ggml) {
            size_t etbl_off = off;
            HostGGMLExpertDesc *ed = (HostGGMLExpertDesc *)(io + etbl_off);
            off = align256(off + 8 * sizeof(HostGGMLExpertDesc));
            size_t ids_off = off;
            int *eids = (int *)(io + ids_off);
            off = align256(off + 8 * sizeof(int));
            if (off > g_io_cap) return 0;

            for (int i = 0; i < k; i++) {
                id<MTLBuffer> b13 = (__bridge id<MTLBuffer>)experts[i].w13_raw;
                id<MTLBuffer> b2  = (__bridge id<MTLBuffer>)experts[i].w2_raw;
                ed[i].w13_raw = [b13 gpuAddress];
                ed[i].w13_sc  = 0;
                ed[i].w2_raw  = [b2 gpuAddress];
                ed[i].w2_sc   = 0;
                ed[i].w13_gs  = experts[i].w13_gs;
                ed[i].w2_gs   = experts[i].w2_gs;
                eids[i] = i;
                [enc useResource:b13 usage:MTLResourceUsageRead];
                [enc useResource:b2 usage:MTLResourceUsageRead];
            }

            HostGGMLMoeIndParams gp13 = {2 * inter, hidden, 0, 1};
            id<MTLComputePipelineState> pso13 = g_p_ggml_ind[experts[0].w13_ggml_type];
            [enc setComputePipelineState:pso13];
            [enc setBuffer:g_io_buf offset:etbl_off atIndex:0];
            [enc setBuffer:g_io_buf offset:ids_off atIndex:1];
            [enc setBuffer:g_io_buf offset:x_off atIndex:2];
            [enc setBuffer:g_io_buf offset:w13_off atIndex:3];
            [enc setBytes:&gp13 length:sizeof(gp13) atIndex:4];
            if (experts[0].w13_ggml_type == 40) {
                [enc setBuffer:g_fp8_lut offset:0 atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), (NSUInteger)k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            HostSituParams sp = {k * inter, gate_beta, up_beta};
            [enc setComputePipelineState:g_p_situ];
            [enc setBuffer:g_io_buf offset:w13_off atIndex:0];
            [enc setBuffer:g_io_buf offset:act_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k * inter + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            HostGGMLMoeIndParams gp2 = {hidden, inter, 1, 0};
            id<MTLComputePipelineState> pso2 = g_p_ggml_ind[experts[0].w2_ggml_type];
            [enc setComputePipelineState:pso2];
            [enc setBuffer:g_io_buf offset:etbl_off atIndex:0];
            [enc setBuffer:g_io_buf offset:ids_off atIndex:1];
            [enc setBuffer:g_io_buf offset:act_off atIndex:2];
            [enc setBuffer:g_io_buf offset:w2_off atIndex:3];
            [enc setBytes:&gp2 length:sizeof(gp2) atIndex:4];
            if (experts[0].w2_ggml_type == 40) {
                [enc setBuffer:g_fp8_lut offset:0 atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), (NSUInteger)k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (is_nvfp4) {
            HostMoe8Params mp13 = {2 * inter, hidden, 1, {0}};
            HostMoe8Params mp2  = {hidden, inter, 0, {0}};
            id<MTLBuffer> r13[8], s13[8], r2[8], s2[8];
            for (int i = 0; i < 8; i++) {
                int src = i < k ? i : 0;
                r13[i] = (__bridge id<MTLBuffer>)experts[src].w13_raw;
                s13[i] = (__bridge id<MTLBuffer>)experts[src].w13_scale;
                r2[i]  = (__bridge id<MTLBuffer>)experts[src].w2_raw;
                s2[i]  = (__bridge id<MTLBuffer>)experts[src].w2_scale;
                if (i < k) {
                    mp13.gs[i] = experts[i].w13_gs;
                    mp2.gs[i]  = experts[i].w2_gs;
                }
            }
            [enc setComputePipelineState:g_p_nvfp4_moe];
            for (int i = 0; i < 8; i++) {
                [enc setBuffer:r13[i] offset:0 atIndex:(NSUInteger)i];
                [enc setBuffer:s13[i] offset:0 atIndex:(NSUInteger)(8 + i)];
            }
            [enc setBuffer:g_io_buf offset:x_off atIndex:16];
            [enc setBuffer:g_io_buf offset:w13_off atIndex:17];
            [enc setBytes:&mp13 length:sizeof(mp13) atIndex:18];
            [enc setBuffer:g_fp8_lut offset:0 atIndex:19];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((2 * inter + 7) / 8), (NSUInteger)k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            HostSituParams sp = {k * inter, gate_beta, up_beta};
            [enc setComputePipelineState:g_p_situ];
            [enc setBuffer:g_io_buf offset:w13_off atIndex:0];
            [enc setBuffer:g_io_buf offset:act_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k * inter + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:g_p_nvfp4_moe];
            for (int i = 0; i < 8; i++) {
                [enc setBuffer:r2[i] offset:0 atIndex:(NSUInteger)i];
                [enc setBuffer:s2[i] offset:0 atIndex:(NSUInteger)(8 + i)];
            }
            [enc setBuffer:g_io_buf offset:act_off atIndex:16];
            [enc setBuffer:g_io_buf offset:w2_off atIndex:17];
            [enc setBytes:&mp2 length:sizeof(mp2) atIndex:18];
            [enc setBuffer:g_fp8_lut offset:0 atIndex:19];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 7) / 8), (NSUInteger)k, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            for (int i = 0; i < k; i++) {
                encode_matvec(enc, experts[i].w13_raw, experts[i].w13_scale,
                              g_io_buf, x_off, g_io_buf, w13_off + (size_t)i * w13_stride,
                              2 * inter, hidden, experts[i].kind, experts[i].w13_gs);
            }

            HostSituParams sp = {k * inter, gate_beta, up_beta};
            [enc setComputePipelineState:g_p_situ];
            [enc setBuffer:g_io_buf offset:w13_off atIndex:0];
            [enc setBuffer:g_io_buf offset:act_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((k * inter + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            for (int i = 0; i < k; i++) {
                encode_matvec(enc, experts[i].w2_raw, experts[i].w2_scale,
                              g_io_buf, act_off + (size_t)i * act_stride,
                              g_io_buf, w2_off + (size_t)i * w2_stride,
                              hidden, inter, experts[i].kind, experts[i].w2_gs);
            }
        }

        HostWSumParams wp = {k, hidden};
        [enc setComputePipelineState:g_p_wsum];
        [enc setBuffer:g_io_buf offset:w2_off atIndex:0];
        [enc setBuffer:g_io_buf offset:wt_off atIndex:1];
        [enc setBuffer:g_io_buf offset:out_off atIndex:2];
        [enc setBytes:&wp length:sizeof(wp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((hidden + 127) / 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    memcpy(out, io + out_off, (size_t)hidden * sizeof(float));
    return 1;
}

typedef struct {
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int rel_limit;
    int is_swa;
    int window;
    int pos;
    int start_pos;
    float inv_sqrt_d;
} HostAttnParams;

int metal_run_attn_and_wo(const float *q, const float *r, const float *sinks, const float *gate,
                          const float *rel_proj, int rel_limit, int d_rel,
                          void *k_buf, void *v_buf,
                          void *wo_raw_buf, int wo_rows, int wo_cols, int wo_kind, float wo_gs,
                          float *wo_out,
                          int heads, int kv_heads, int head_dim,
                          int is_swa, int window, int pos, int start_pos, float inv_sqrt_d) {
    int n_ctx = pos - start_pos + 1;
    if (!g_dev || head_dim != 128 || n_ctx > 2048) return 0;

    uint8_t *io = (uint8_t *)[g_io_buf contents];
    size_t off = 0;

    size_t q_bytes = (size_t)(heads * head_dim) * sizeof(float);
    size_t r_bytes = (size_t)(heads * d_rel) * sizeof(float);
    size_t s_bytes = (size_t)heads * sizeof(float);
    size_t rp_bytes = (size_t)(rel_limit * d_rel) * sizeof(float);

    size_t q_off = off; memcpy(io + q_off, q, q_bytes); off = align256(off + q_bytes);
    size_t r_off = off; memcpy(io + r_off, r, r_bytes); off = align256(off + r_bytes);
    size_t s_off = off; memcpy(io + s_off, sinks, s_bytes); off = align256(off + s_bytes);
    size_t g_off = off; memcpy(io + g_off, gate, q_bytes); off = align256(off + q_bytes);
    size_t rp_off = off;
    if (rp_bytes > 0) { memcpy(io + rp_off, rel_proj, rp_bytes); off = align256(off + rp_bytes); }
    size_t aout_off = off; off = align256(off + q_bytes);
    size_t wout_off = off; off = align256(off + (size_t)wo_rows * sizeof(float));
    if (off > g_io_cap) return 0;

    HostAttnParams ap = {heads, kv_heads, head_dim, d_rel, rel_limit, is_swa, window, pos, start_pos, inv_sqrt_d};
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)k_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:g_p_attn];
        [enc setBuffer:g_io_buf offset:q_off atIndex:0];
        [enc setBuffer:g_io_buf offset:r_off atIndex:1];
        [enc setBuffer:g_io_buf offset:s_off atIndex:2];
        [enc setBuffer:g_io_buf offset:g_off atIndex:3];
        [enc setBuffer:g_io_buf offset:rp_off atIndex:4];
        [enc setBuffer:kb offset:0 atIndex:5];
        [enc setBuffer:vb offset:0 atIndex:6];
        [enc setBuffer:g_io_buf offset:aout_off atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_matvec(enc, wo_raw_buf, NULL, g_io_buf, aout_off, g_io_buf, wout_off,
                      wo_rows, wo_cols, wo_kind, wo_gs);

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    memcpy(wo_out, io + wout_off, (size_t)wo_rows * sizeof(float));
    return 1;
}

typedef struct {
    int rows;
    int cols;
    int nb;
    int split_gate_up;
    float gs;
} HostGGMLMultiParams;

static int ensure_gguf_scratch(size_t need) {
    if (g_gguf_scratch && need <= g_gguf_scratch_cap) return 1;
    size_t cap = (size_t)32 << 20;
    while (cap < need) {
        if (cap >= ((size_t)512 << 20)) return 0;
        cap *= 2;
    }
    id<MTLBuffer> b = [g_dev newBufferWithLength:cap options:MTLResourceStorageModeShared];
    if (!b) return 0;
    g_gguf_scratch = b;
    g_gguf_scratch_cap = cap;
    return 1;
}

static void encode_ggml_multi(id<MTLComputeCommandEncoder> enc, int ggml_type,
                               id<MTLBuffer> raw, id<MTLBuffer> scratch,
                               size_t x_off, size_t out_off,
                               int rows, int cols, int nb, int split, float gs) {
    HostGGMLMultiParams mp = {rows, cols, nb, split, gs};
    [enc setComputePipelineState:g_p_ggml_multi[ggml_type]];
    [enc setBuffer:raw offset:0 atIndex:0];
    [enc setBuffer:scratch offset:x_off atIndex:1];
    [enc setBuffer:scratch offset:out_off atIndex:2];
    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    if (ggml_type == 40) {
        [enc setBuffer:g_fp8_lut offset:0 atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 7) / 8), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

#define GGUF_TILE 8

typedef struct {
    uint64_t raw;
    uint64_t x;
    uint64_t out;
    int nb;
    int rows;
    int cols;
    int split;
    float gs;
    int pad0;
} MultiIDDesc;

static int metal_run_moe_gguf_id_ex(const MetalGGUFExpert *experts, int n_exp,
                                     const float **xs, float **outs,
                                     id<MTLBuffer> pipe_buf, size_t norm_off, size_t moe_off,
                                     int n_tok, int hidden, int inter, float gate_beta, float up_beta,
                                     const int *tok_pos, const float *tok_wt, int k,
                                     void (*post_fn)(void *, void *), void *post_ctx) {
    if (!g_p_situ || n_exp <= 0) return 0;
    int t13 = experts[0].w13_type;
    int t2 = experts[0].w2_type;
    if (t13 < 0 || t13 >= 64 || t2 < 0 || t2 >= 64) return 0;
    id<MTLComputePipelineState> p13_mm32 = g_p_ggml_mm32[t13];
    id<MTLComputePipelineState> p2_mm32 = g_p_ggml_mm32[t2];
    bool use_mm32 = (p13_mm32 != nil && p2_mm32 != nil);
    if (!use_mm32 && !(t13 == 19 && t2 == 42 && g_p_iq1_s_multi_id && g_p_q2_0_multi_id)) return 0;
    int tile_sz = use_mm32 ? 32 : GGUF_TILE;
    int ntiles = 0;
    for (int i = 0; i < n_exp; i++) {
        if (experts[i].w13_type != t13 || experts[i].w2_type != t2) return 0;
        if (experts[i].nb <= 0 || experts[i].nb > METAL_GGUF_NB_MAX) return 0;
        if (!experts[i].w13_raw || !experts[i].w2_raw) return 0;
        ntiles += (experts[i].nb + tile_sz - 1) / tile_sz;
    }
    if (ntiles <= 0) return 0;

    typedef struct { int exp, bi0, nb; } Tile;
    Tile *tiles = (Tile *)calloc((size_t)ntiles, sizeof(Tile));
    if (!tiles) return 0;
    int ti = 0;
    size_t x_bytes = 0, w13_bytes = 0, act_bytes = 0, w2_bytes = 0;
    int sum_nb = 0;
    for (int i = 0; i < n_exp; i++) {
        for (int bi0 = 0; bi0 < experts[i].nb; bi0 += tile_sz) {
            int nb = experts[i].nb - bi0;
            if (nb > tile_sz) nb = tile_sz;
            tiles[ti].exp = i;
            tiles[ti].bi0 = bi0;
            tiles[ti].nb = nb;
            ti++;
            sum_nb += nb;
            x_bytes += (size_t)nb * (size_t)hidden * sizeof(float);
            w13_bytes += (size_t)nb * (size_t)(2 * inter) * sizeof(float);
            act_bytes += (size_t)nb * (size_t)inter * sizeof(float);
            w2_bytes += (size_t)nb * (size_t)hidden * sizeof(float);
        }
    }
    size_t desc_bytes = (size_t)ntiles * sizeof(MultiIDDesc);
    size_t x_off = align256(desc_bytes * 2);
    size_t w13_off = align256(x_off + x_bytes);
    size_t act_off = align256(w13_off + w13_bytes);
    size_t w2_off = align256(act_off + act_bytes);
    size_t slot_bytes = (size_t)n_tok * (size_t)k * sizeof(int);
    size_t wt_bytes = (size_t)n_tok * (size_t)k * sizeof(float);
    size_t out_bytes = (size_t)n_tok * (size_t)hidden * sizeof(float);
    size_t slot_off = align256(w2_off + w2_bytes);
    size_t wt_off = align256(slot_off + slot_bytes);
    size_t out_off = align256(wt_off + wt_bytes);
    size_t need = out_off + out_bytes;
    if (!ensure_gguf_scratch(need)) {
        free(tiles);
        return 0;
    }
    uint8_t *io = (uint8_t *)[g_gguf_scratch contents];
    uint64_t base = [g_gguf_scratch gpuAddress];
    MultiIDDesc *d13 = (MultiIDDesc *)(io);
    MultiIDDesc *d2 = (MultiIDDesc *)(io + desc_bytes);
    size_t xo = x_off, wo = w13_off, ao = act_off, yo = w2_off;
    int *exp_tok_slot = (int *)malloc((size_t)n_exp * (size_t)n_tok * sizeof(int));
    if (!exp_tok_slot) {
        free(tiles);
        return 0;
    }
    memset(exp_tok_slot, -1, (size_t)n_exp * (size_t)n_tok * sizeof(int));
    int w2_idx = 0;
    const float *pipe_norm_base = pipe_buf ? (const float *)((const uint8_t *)[pipe_buf contents] + norm_off) : NULL;
    for (int t = 0; t < ntiles; t++) {
        const MetalGGUFExpert *e = &experts[tiles[t].exp];
        for (int bi = 0; bi < tiles[t].nb; bi++) {
            int tok = e->tok_idx[tiles[t].bi0 + bi];
            const float *src = pipe_norm_base ? (pipe_norm_base + (size_t)tok * (size_t)hidden) : xs[tok];
            memcpy(io + xo + (size_t)bi * (size_t)hidden * sizeof(float), src, (size_t)hidden * sizeof(float));
            exp_tok_slot[(size_t)tiles[t].exp * (size_t)n_tok + (size_t)tok] = w2_idx + bi;
        }
        w2_idx += tiles[t].nb;
        id<MTLBuffer> b13 = (__bridge id<MTLBuffer>)e->w13_raw;
        id<MTLBuffer> b2 = (__bridge id<MTLBuffer>)e->w2_raw;
        d13[t].raw = [b13 gpuAddress];
        d13[t].x = base + xo;
        d13[t].out = base + wo;
        d13[t].nb = tiles[t].nb;
        d13[t].rows = 2 * inter;
        d13[t].cols = hidden;
        d13[t].split = 1;
        d13[t].gs = e->w13_gs;
        d13[t].pad0 = 0;
        d2[t].raw = [b2 gpuAddress];
        d2[t].x = base + ao;
        d2[t].out = base + yo;
        d2[t].nb = tiles[t].nb;
        d2[t].rows = hidden;
        d2[t].cols = inter;
        d2[t].split = 0;
        d2[t].gs = e->w2_gs;
        d2[t].pad0 = 0;
        xo += (size_t)tiles[t].nb * (size_t)hidden * sizeof(float);
        wo += (size_t)tiles[t].nb * (size_t)(2 * inter) * sizeof(float);
        ao += (size_t)tiles[t].nb * (size_t)inter * sizeof(float);
        yo += (size_t)tiles[t].nb * (size_t)hidden * sizeof(float);
    }
    bool use_gpu_reduce = (g_p_moe_reduce != nil);
    if (use_gpu_reduce) {
        int *slots_dst = (int *)(io + slot_off);
        for (int t = 0; t < n_tok; t++) {
            for (int j = 0; j < k; j++) {
                int pos = tok_pos[(size_t)t * (size_t)k + (size_t)j];
                slots_dst[(size_t)t * (size_t)k + (size_t)j] =
                    (pos >= 0 && pos < n_exp) ? exp_tok_slot[(size_t)pos * (size_t)n_tok + (size_t)t] : -1;
            }
        }
        memcpy(io + wt_off, tok_wt, wt_bytes);
    }
    free(exp_tok_slot);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (int i = 0; i < n_exp; i++) {
            [enc useResource:(__bridge id<MTLBuffer>)experts[i].w13_raw usage:MTLResourceUsageRead];
            [enc useResource:(__bridge id<MTLBuffer>)experts[i].w2_raw usage:MTLResourceUsageRead];
        }
        id<MTLComputePipelineState> p13 = use_mm32 ? p13_mm32 : (g_p_iq1_s_l4 ? g_p_iq1_s_l4 : g_p_iq1_s_multi_id);
        NSUInteger g13 = (use_mm32 || g_p_iq1_s_l4) ? (NSUInteger)((2 * inter + 31) / 32) : (NSUInteger)((2 * inter + 7) / 8);
        [enc setComputePipelineState:p13];
        [enc setBuffer:g_gguf_scratch offset:0 atIndex:0];
        if (t13 == 40) [enc setBuffer:g_fp8_lut offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(g13, (NSUInteger)ntiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        HostSituParams sp = {sum_nb * inter, gate_beta, up_beta};
        [enc setComputePipelineState:g_p_situ];
        [enc setBuffer:g_gguf_scratch offset:w13_off atIndex:0];
        [enc setBuffer:g_gguf_scratch offset:act_off atIndex:1];
        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((sum_nb * inter + 127) / 128), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        id<MTLComputePipelineState> p2 = use_mm32 ? p2_mm32 : (g_p_q2_0_l4 ? g_p_q2_0_l4 : g_p_q2_0_multi_id);
        NSUInteger g2 = (use_mm32 || g_p_q2_0_l4) ? (NSUInteger)((hidden + 31) / 32) : (NSUInteger)((hidden + 7) / 8);
        [enc setComputePipelineState:p2];
        [enc setBuffer:g_gguf_scratch offset:desc_bytes atIndex:0];
        if (t2 == 40) [enc setBuffer:g_fp8_lut offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(g2, (NSUInteger)ntiles, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (use_gpu_reduce) {
            struct { int n_tok; int hidden; int k; } rp = {n_tok, hidden, k};
            [enc setComputePipelineState:g_p_moe_reduce];
            [enc setBuffer:g_gguf_scratch offset:w2_off atIndex:0];
            [enc setBuffer:g_gguf_scratch offset:slot_off atIndex:1];
            [enc setBuffer:g_gguf_scratch offset:wt_off atIndex:2];
            [enc setBuffer:(pipe_buf ? pipe_buf : g_gguf_scratch) offset:(pipe_buf ? moe_off : out_off) atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)hidden, (NSUInteger)n_tok, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (post_fn) {
                post_fn((__bridge void *)enc, post_ctx);
            }
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            free(tiles);
            return 0;
        }
        static int prof_moe = -1;
        if (prof_moe < 0) prof_moe = getenv("INKLING_PROF_MOE") != NULL ? 1 : 0;
        if (prof_moe) {
            static int pm_cnt = 0;
            if (pm_cnt < 25) {
                pm_cnt++;
                fprintf(stderr, "moe_id   n_exp=%3d ntiles=%3d t13=%2d t2=%2d gpu=%.2fms (n_tok=%d)\n",
                        n_exp, ntiles, experts[0].w13_type, experts[0].w2_type,
                        (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0, n_tok);
            }
        }
    }
    if (use_gpu_reduce) {
        if (!pipe_buf) {
            const uint8_t *out_src = io + out_off;
            for (int t = 0; t < n_tok; t++) {
                memcpy(outs[t], out_src + (size_t)t * (size_t)hidden * sizeof(float), (size_t)hidden * sizeof(float));
            }
        }
        free(tiles);
        return 1;
    }
    if (pipe_buf) {
        free(tiles);
        return 0;
    }
    for (int t = 0; t < n_tok; t++) {
        memset(outs[t], 0, (size_t)hidden * sizeof(float));
    }
    float **w2ptr = (float **)calloc((size_t)n_exp * (size_t)n_tok, sizeof(float *));
    if (!w2ptr) {
        free(tiles);
        return 0;
    }
    yo = w2_off;
    for (int t = 0; t < ntiles; t++) {
        const MetalGGUFExpert *e = &experts[tiles[t].exp];
        for (int bi = 0; bi < tiles[t].nb; bi++) {
            int tok = e->tok_idx[tiles[t].bi0 + bi];
            w2ptr[(size_t)tiles[t].exp * (size_t)n_tok + (size_t)tok] =
                (float *)(io + yo + (size_t)bi * (size_t)hidden * sizeof(float));
        }
        yo += (size_t)tiles[t].nb * (size_t)hidden * sizeof(float);
    }
    for (int t = 0; t < n_tok; t++) {
        float *dst = outs[t];
        for (int j = 0; j < k; j++) {
            int pos = tok_pos[(size_t)t * (size_t)k + (size_t)j];
            if (pos < 0 || pos >= n_exp) continue;
            float wt = tok_wt[(size_t)t * (size_t)k + (size_t)j];
            const float *src = w2ptr[(size_t)pos * (size_t)n_tok + (size_t)t];
            if (!src) continue;
            for (int d = 0; d < hidden; d++) dst[d] = fmaf(wt, src[d], dst[d]);
        }
    }
    free(w2ptr);
    free(tiles);
    return 1;
}

int metal_run_moe_gguf_pipe(const MetalGGUFExpert *experts, int n_exp,
                            void *pipe_buf, size_t norm_off, size_t moe_off,
                            int n_tok, int hidden, int inter, float gate_beta, float up_beta,
                            const int *tok_pos, const float *tok_wt, int k,
                            void (*post_fn)(void *enc, void *ctx), void *post_ctx) {
    if (!g_dev || !pipe_buf || n_exp <= 0 || n_exp > 256 || n_tok <= 0 || n_tok > 1024) return 0;
    if (hidden <= 0 || inter <= 0 || hidden > 4096 || inter > 4096) return 0;
    if (!tok_pos || !tok_wt || k <= 0 || k > 16) return 0;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)pipe_buf;
    return metal_run_moe_gguf_id_ex(experts, n_exp, NULL, NULL, pb, norm_off, moe_off,
                                    n_tok, hidden, inter, gate_beta, up_beta,
                                    tok_pos, tok_wt, k, post_fn, post_ctx);
}

int metal_run_moe_gguf(const MetalGGUFExpert *experts, int n_exp,
                       const float **xs, float **outs, int n_tok,
                       int hidden, int inter, float gate_beta, float up_beta,
                       const int *tok_pos, const float *tok_wt, int k) {
    if (!g_dev || n_exp <= 0 || n_exp > 256 || n_tok <= 0 || n_tok > 1024) return 0;
    if (hidden <= 0 || inter <= 0 || hidden > 4096 || inter > 4096) return 0;
    if (!tok_pos || !tok_wt || k <= 0 || k > 16) return 0;
    if (metal_run_moe_gguf_id_ex(experts, n_exp, xs, outs, nil, 0, 0,
                                 n_tok, hidden, inter, gate_beta, up_beta,
                                 tok_pos, tok_wt, k, NULL, NULL)) return 1;
    int ntiles = 0;
    for (int i = 0; i < n_exp; i++) {
        int nb = experts[i].nb;
        int t13 = experts[i].w13_type;
        int t2 = experts[i].w2_type;
        if (nb <= 0 || nb > METAL_GGUF_NB_MAX) return 0;
        if (t13 < 0 || t13 >= 64 || t2 < 0 || t2 >= 64) return 0;
        if (!g_p_ggml_multi[t13] || !g_p_ggml_multi[t2]) return 0;
        if (!experts[i].w13_raw || !experts[i].w2_raw) return 0;
        ntiles += (nb + GGUF_TILE - 1) / GGUF_TILE;
    }
    if (ntiles <= 0) return 0;

    typedef struct {
        int exp, bi0, nb;
        size_t x_off, w13_off, act_off, w2_off;
    } Tile;
    Tile *tiles = (Tile *)calloc((size_t)ntiles, sizeof(Tile));
    if (!tiles) return 0;
    size_t off = 0;
    int ti = 0;
    for (int i = 0; i < n_exp; i++) {
        for (int bi0 = 0; bi0 < experts[i].nb; bi0 += GGUF_TILE) {
            int nb = experts[i].nb - bi0;
            if (nb > GGUF_TILE) nb = GGUF_TILE;
            Tile *t = &tiles[ti++];
            t->exp = i;
            t->bi0 = bi0;
            t->nb = nb;
            t->x_off = off;
            off = align256(off + (size_t)nb * (size_t)hidden * sizeof(float));
            t->w13_off = off;
            off = align256(off + (size_t)nb * (size_t)(2 * inter) * sizeof(float));
            t->act_off = off;
            off = align256(off + (size_t)nb * (size_t)inter * sizeof(float));
            t->w2_off = off;
            off = align256(off + (size_t)nb * (size_t)hidden * sizeof(float));
        }
    }
    if (!ensure_gguf_scratch(off)) {
        free(tiles);
        return 0;
    }
    uint8_t *io = (uint8_t *)[g_gguf_scratch contents];
    for (int k = 0; k < ntiles; k++) {
        Tile *t = &tiles[k];
        const MetalGGUFExpert *e = &experts[t->exp];
        for (int bi = 0; bi < t->nb; bi++) {
            const float *src = xs[e->tok_idx[t->bi0 + bi]];
            memcpy(io + t->x_off + (size_t)bi * (size_t)hidden * sizeof(float),
                   src, (size_t)hidden * sizeof(float));
        }
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        for (int k = 0; k < ntiles; k++) {
            Tile *t = &tiles[k];
            const MetalGGUFExpert *e = &experts[t->exp];
            id<MTLBuffer> raw13 = (__bridge id<MTLBuffer>)e->w13_raw;
            id<MTLBuffer> raw2 = (__bridge id<MTLBuffer>)e->w2_raw;
            encode_ggml_multi(enc, e->w13_type, raw13, g_gguf_scratch, t->x_off, t->w13_off,
                              2 * inter, hidden, t->nb, 1, e->w13_gs);
            HostSituParams sp = {t->nb * inter, gate_beta, up_beta};
            [enc setComputePipelineState:g_p_situ];
            [enc setBuffer:g_gguf_scratch offset:t->w13_off atIndex:0];
            [enc setBuffer:g_gguf_scratch offset:t->act_off atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t->nb * inter + 127) / 128), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            encode_ggml_multi(enc, e->w2_type, raw2, g_gguf_scratch, t->act_off, t->w2_off,
                              hidden, inter, t->nb, 0, e->w2_gs);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            free(tiles);
            return 0;
        }
        static int prof_moe_fb = -1;
        if (prof_moe_fb < 0) prof_moe_fb = getenv("INKLING_PROF_MOE") != NULL ? 1 : 0;
        if (prof_moe_fb) {
            static int pm_fb_cnt = 0;
            if (pm_fb_cnt < 25) {
                pm_fb_cnt++;
                fprintf(stderr, "moe_fb   n_exp=%3d ntiles=%3d t13=%2d t2=%2d gpu=%.2fms (n_tok=%d)\n",
                        n_exp, ntiles, experts[0].w13_type, experts[0].w2_type,
                        (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0, n_tok);
            }
        }
    }

    for (int t = 0; t < n_tok; t++) {
        memset(outs[t], 0, (size_t)hidden * sizeof(float));
    }
    // Build w2 output pointer lookup: [exp][tok] -> float* into scratch.
    float **w2ptr = (float **)calloc((size_t)n_exp * (size_t)n_tok, sizeof(float *));
    if (!w2ptr) {
        free(tiles);
        return 0;
    }
    for (int kk = 0; kk < ntiles; kk++) {
        Tile *t = &tiles[kk];
        const MetalGGUFExpert *e = &experts[t->exp];
        for (int bi = 0; bi < t->nb; bi++) {
            int tok = e->tok_idx[t->bi0 + bi];
            w2ptr[(size_t)t->exp * (size_t)n_tok + (size_t)tok] =
                (float *)(io + t->w2_off + (size_t)bi * (size_t)hidden * sizeof(float));
        }
    }
    // Accumulate per token in top-k order with fused multiply-add, matching the
    // decode path's weighted_sum_batch kernel (fma, top-k order).
    for (int t = 0; t < n_tok; t++) {
        float *dst = outs[t];
        for (int j = 0; j < k; j++) {
            int pos = tok_pos[(size_t)t * (size_t)k + (size_t)j];
            if (pos < 0 || pos >= n_exp) continue;
            float wt = tok_wt[(size_t)t * (size_t)k + (size_t)j];
            const float *src = w2ptr[(size_t)pos * (size_t)n_tok + (size_t)t];
            if (!src) continue;
            for (int d = 0; d < hidden; d++) dst[d] = fmaf(wt, src[d], dst[d]);
        }
    }
    free(w2ptr);
    free(tiles);
    return 1;
}

typedef struct {
    int heads;
    int kv_heads;
    int head_dim;
    int d_rel;
    int rel_limit;
    int is_swa;
    int window;
    int base_pos;
    int n_q;
    float inv_sqrt_d;
} HostAttnBatchParams;

void metal_encode_attn_batch_ext(id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> q, size_t q_off,
                                 id<MTLBuffer> r, size_t r_off,
                                 id<MTLBuffer> sinks, size_t s_off,
                                 id<MTLBuffer> gate, size_t g_off,
                                 id<MTLBuffer> rel,
                                 id<MTLBuffer> k, id<MTLBuffer> v,
                                 id<MTLBuffer> out, size_t out_off,
                                 int heads, int kv_heads, int head_dim, int d_rel, int rel_limit,
                                 int is_swa, int window, int base_pos, int n_q,
                                 float inv_sqrt_d, int is_q4) {
    if (!enc || n_q <= 0 || heads <= 0 || head_dim != 128) return;
    id<MTLComputePipelineState> pso = is_q4 ? g_p_q4_attn_batch : g_p_bf16_attn_batch;
    if (!pso) return;
    if (!is_q4 && (!is_swa || window > 2048)) return;
    HostAttnBatchParams ap = {heads, kv_heads, head_dim, d_rel, rel_limit, is_swa, window, base_pos, n_q, inv_sqrt_d};
    if (!rel) rel = q;
    [enc setComputePipelineState:pso];
    [enc setBuffer:q offset:q_off atIndex:0];
    [enc setBuffer:r offset:r_off atIndex:1];
    [enc setBuffer:sinks offset:s_off atIndex:2];
    [enc setBuffer:gate offset:g_off atIndex:3];
    [enc setBuffer:rel offset:0 atIndex:4];
    [enc setBuffer:k offset:0 atIndex:5];
    [enc setBuffer:v offset:0 atIndex:6];
    [enc setBuffer:out offset:out_off atIndex:7];
    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)((n_q + 15) / 16), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

int metal_run_attn_batch(const float **qs, const float **rs, const float **sinks, const float **gates,
                         float **outs, const float *rel_proj, int rel_limit, int d_rel,
                         void *k_buf, void *v_buf, int is_q4,
                         int n_q, int heads, int kv_heads, int head_dim,
                         int is_swa, int window, int base_pos, float inv_sqrt_d) {
    if (!g_dev || !g_p_q4_attn_batch || !g_p_bf16_attn_batch) return 0;
    if (n_q <= 0 || n_q > 1024 || heads <= 0 || kv_heads <= 0 || head_dim != 128) return 0;
    if (heads % kv_heads != 0 || d_rel < 0 || d_rel > 32) return 0;
    if (!k_buf || !v_buf) return 0;
    if (rel_limit < 0) return 0;
    if (rel_limit > 0 && !rel_proj) return 0;
    int max_ctx = 0;
    for (int q = 0; q < n_q; q++) {
        int pos = base_pos + q;
        int sp = 0;
        if (is_swa && window > 0 && pos + 1 > window) sp = pos + 1 - window;
        int n = pos - sp + 1;
        if (n > max_ctx) max_ctx = n;
    }
    if (!is_q4 && max_ctx > 2048) return 0;
    if (is_q4 && !is_swa) {
        // global Q4 attends the full prefix; no extra limit
    }

    size_t q_bytes = (size_t)n_q * (size_t)heads * (size_t)head_dim * sizeof(float);
    size_t r_bytes = (size_t)n_q * (size_t)heads * (size_t)(d_rel > 0 ? d_rel : 1) * sizeof(float);
    size_t s_bytes = (size_t)n_q * (size_t)heads * sizeof(float);
    size_t rel_bytes = (size_t)(rel_limit > 0 ? rel_limit : 1) * (size_t)(d_rel > 0 ? d_rel : 1) * sizeof(float);
    size_t off = 0;
    size_t q_off = off; off = align256(off + q_bytes);
    size_t r_off = off; off = align256(off + r_bytes);
    size_t s_off = off; off = align256(off + s_bytes);
    size_t g_off = off; off = align256(off + q_bytes);
    size_t rel_off = off; off = align256(off + rel_bytes);
    size_t out_off = off; off = align256(off + q_bytes);
    if (!ensure_gguf_scratch(off)) return 0;
    uint8_t *io = (uint8_t *)[g_gguf_scratch contents];

    size_t q_stride = (size_t)heads * (size_t)head_dim;
    size_t r_stride = (size_t)heads * (size_t)(d_rel > 0 ? d_rel : 1);
    for (int q = 0; q < n_q; q++) {
        memcpy(io + q_off + (size_t)q * q_stride * sizeof(float), qs[q], q_stride * sizeof(float));
        if (d_rel > 0) {
            memcpy(io + r_off + (size_t)q * (size_t)heads * (size_t)d_rel * sizeof(float),
                   rs[q], (size_t)heads * (size_t)d_rel * sizeof(float));
        }
        memcpy(io + s_off + (size_t)q * (size_t)heads * sizeof(float), sinks[q], (size_t)heads * sizeof(float));
        memcpy(io + g_off + (size_t)q * q_stride * sizeof(float), gates[q], q_stride * sizeof(float));
    }
    if (rel_limit > 0 && d_rel > 0) {
        memcpy(io + rel_off, rel_proj, (size_t)rel_limit * (size_t)d_rel * sizeof(float));
    }

    HostAttnBatchParams ap = {heads, kv_heads, head_dim, d_rel, rel_limit, is_swa, window, base_pos, n_q, inv_sqrt_d};
    id<MTLBuffer> kb = (__bridge id<MTLBuffer>)k_buf;
    id<MTLBuffer> vb = (__bridge id<MTLBuffer>)v_buf;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:is_q4 ? g_p_q4_attn_batch : g_p_bf16_attn_batch];
        [enc setBuffer:g_gguf_scratch offset:q_off atIndex:0];
        [enc setBuffer:g_gguf_scratch offset:r_off atIndex:1];
        [enc setBuffer:g_gguf_scratch offset:s_off atIndex:2];
        [enc setBuffer:g_gguf_scratch offset:g_off atIndex:3];
        [enc setBuffer:g_gguf_scratch offset:rel_off atIndex:4];
        [enc setBuffer:kb offset:0 atIndex:5];
        [enc setBuffer:vb offset:0 atIndex:6];
        [enc setBuffer:g_gguf_scratch offset:out_off atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)heads, (NSUInteger)((n_q + 15) / 16), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
    }
    for (int q = 0; q < n_q; q++) {
        memcpy(outs[q], io + out_off + (size_t)q * q_stride * sizeof(float), q_stride * sizeof(float));
    }
    (void)r_stride;
    return 1;
}

uint64_t metal_buf_gpu_addr(void *buf_handle) {
    if (!buf_handle) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf_handle;
    return [b gpuAddress];
}

id<MTLDevice> metal_get_device(void) { return g_dev; }
id<MTLCommandQueue> metal_get_queue(void) { return g_queue; }
id<MTLBuffer> metal_get_fp8_lut(void) { return g_fp8_lut; }
id<MTLBuffer> metal_get_ue8m0_lut(void) { return g_ue8m0_lut; }
id<MTLComputePipelineState> metal_get_situ_pso(void) { return g_p_situ; }
id<MTLComputePipelineState> metal_get_situ_ind_pso(void) { return g_p_situ_ind; }
id<MTLComputePipelineState> metal_get_mm32_pso(int ggml_type) {
    if (ggml_type < 0 || ggml_type >= 64) return nil;
    return g_p_ggml_mm32[ggml_type];
}
id<MTLComputePipelineState> metal_get_mm64_pso(int ggml_type) {
    if (ggml_type < 0 || ggml_type >= 64) return nil;
    return g_p_ggml_mm64[ggml_type];
}
id<MTLComputePipelineState> metal_get_moe_reduce_pso(void) { return g_p_moe_reduce; }
id<MTLBuffer> metal_get_gguf_scratch_buf(size_t need) {
    if (!ensure_gguf_scratch(need)) return nil;
    return g_gguf_scratch;
}
id<MTLComputePipelineState> metal_get_wsum_pso(void) { return g_p_wsum; }
id<MTLComputePipelineState> metal_get_attn_pso(void) { return g_p_attn; }

void metal_encode_matvec_ext(id<MTLComputeCommandEncoder> enc,
                             void *raw_h, void *scale_h,
                             id<MTLBuffer> x_buf, size_t x_off,
                             id<MTLBuffer> out_buf, size_t out_off,
                             int rows, int cols, int kind, float gs) {
    encode_matvec(enc, raw_h, scale_h, x_buf, x_off, out_buf, out_off, rows, cols, kind, gs);
}

typedef struct { int rows; int cols; int nb; } HostGemmQ8Params;

void metal_encode_bf16_multi_ext(id<MTLComputeCommandEncoder> enc,
                                 void *raw_h,
                                 id<MTLBuffer> x_buf, size_t x_off,
                                 id<MTLBuffer> out_buf, size_t out_off,
                                 int rows, int cols, int nb) {
    if (!enc || !g_p_bf16_multi || nb <= 0 || rows <= 0 || cols <= 0 || (cols & 3)) return;
    id<MTLBuffer> raw_b = (__bridge id<MTLBuffer>)raw_h;
    for (int base = 0; base < nb; base += 8) {
        int n = nb - base;
        if (n > 8) n = 8;
        HostGemmQ8Params mp = {rows, cols, n};
        [enc setComputePipelineState:g_p_bf16_multi];
        [enc setBuffer:raw_b offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:x_off + (size_t)base * (size_t)cols * sizeof(float) atIndex:1];
        [enc setBuffer:out_buf offset:out_off + (size_t)base * (size_t)rows * sizeof(float) atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 7) / 8), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void metal_encode_q8_gemm_ext(id<MTLComputeCommandEncoder> enc,
                              void *raw_h, void *scale_h,
                              id<MTLBuffer> x_buf, size_t x_off,
                              id<MTLBuffer> out_buf, size_t out_off,
                              int rows, int cols, int nb) {
    if (!enc || nb <= 0 || rows <= 0 || cols <= 0) return;
    if (!g_p_q8_0_gemm || cols > 3072 || (cols & 31) || !scale_h) {
        for (int i = 0; i < nb; i++) {
            encode_matvec(enc, raw_h, scale_h,
                          x_buf, x_off + (size_t)i * (size_t)cols * sizeof(float),
                          out_buf, out_off + (size_t)i * (size_t)rows * sizeof(float),
                          rows, cols, 4, 1.0f);
        }
        return;
    }
    id<MTLBuffer> raw_b = (__bridge id<MTLBuffer>)raw_h;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scale_h;
    HostGemmQ8Params mp = {rows, cols, nb};
    bool use_mm = g_p_q8_0_gemm_mm != nil;
    [enc setComputePipelineState:use_mm ? g_p_q8_0_gemm_mm : g_p_q8_0_gemm];
    [enc setBuffer:raw_b offset:0 atIndex:0];
    [enc setBuffer:sb offset:0 atIndex:1];
    [enc setBuffer:x_buf offset:x_off atIndex:2];
    [enc setBuffer:out_buf offset:out_off atIndex:3];
    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
    NSUInteger grid_rows = use_mm ? (NSUInteger)((rows + 31) / 32) : (NSUInteger)((rows + 7) / 8);
    NSUInteger grid_nb = use_mm ? (NSUInteger)((nb + 31) / 32) : 1;
    [enc dispatchThreadgroups:MTLSizeMake(grid_rows, grid_nb, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

typedef struct {
    int rows;
    int dot_cols;
    int nb;
    int row_stride;
    int col0;
    int accumulate;
} HostGemmQ8SliceParams;

void metal_encode_q8_gemm_slice_ext(id<MTLComputeCommandEncoder> enc,
                                    void *raw_h, void *scale_h,
                                    id<MTLBuffer> x_buf, size_t x_off,
                                    id<MTLBuffer> out_buf, size_t out_off,
                                    int rows, int dot_cols, int nb, int row_stride, int col0, int accumulate) {
    if (!enc || !g_p_q8_0_gemm_slice || !scale_h || nb <= 0 || rows <= 0) return;
    if (dot_cols <= 0 || (dot_cols & 31) || (col0 & 31) || row_stride < col0 + dot_cols) return;
    id<MTLBuffer> raw_b = (__bridge id<MTLBuffer>)raw_h;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scale_h;
    HostGemmQ8SliceParams mp = {rows, dot_cols, nb, row_stride, col0, accumulate};
    [enc setComputePipelineState:g_p_q8_0_gemm_slice];
    [enc setBuffer:raw_b offset:0 atIndex:0];
    [enc setBuffer:sb offset:0 atIndex:1];
    [enc setBuffer:x_buf offset:x_off atIndex:2];
    [enc setBuffer:out_buf offset:out_off atIndex:3];
    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 7) / 8), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

int metal_run_q8_gemm(void *raw_buf, void *scale_buf, int rows, int cols,
                      const float **xs, float **outs, int n_batch) {
    if (!g_dev || !g_p_q8_0_gemm || !raw_buf || !scale_buf) return 0;
    if (n_batch <= 0 || n_batch > 128 || rows <= 0 || cols <= 0 || cols > 3072 || (cols & 31)) return 0;
    size_t xb = (size_t)n_batch * (size_t)cols * sizeof(float);
    size_t ob = (size_t)n_batch * (size_t)rows * sizeof(float);
    size_t x_off = 0;
    size_t out_off = align256(xb);
    if (out_off + ob > g_io_cap) return 0;
    uint8_t *io = (uint8_t *)[g_io_buf contents];
    for (int i = 0; i < n_batch; i++) {
        memcpy(io + x_off + (size_t)i * (size_t)cols * sizeof(float), xs[i], (size_t)cols * sizeof(float));
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        metal_encode_q8_gemm_ext(enc, raw_buf, scale_buf, g_io_buf, x_off, g_io_buf, out_off, rows, cols, n_batch);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return 0;
    }
    for (int i = 0; i < n_batch; i++) {
        memcpy(outs[i], io + out_off + (size_t)i * (size_t)rows * sizeof(float), (size_t)rows * sizeof(float));
    }
    return 1;
}

void metal_encode_matvec_rows_ext(id<MTLComputeCommandEncoder> enc,
                                  void *raw_h, void *scale_h,
                                  id<MTLBuffer> x_buf, size_t x_off,
                                  id<MTLBuffer> out_buf, size_t out_off,
                                  int row0, int rows, int cols, int kind, float gs) {
    size_t raw_off = 0, sc_off = 0;
    if (kind == 0) {
        raw_off = (size_t)row0 * (size_t)cols * 4;
    } else if (kind == 1) {
        raw_off = (size_t)row0 * (size_t)cols * 2;
    } else if (kind == 4) {
        raw_off = (size_t)row0 * (size_t)cols;
        sc_off = (size_t)row0 * (size_t)(cols / 32) * 2;
    }
    encode_matvec_off(enc, raw_h, raw_off, scale_h, sc_off, x_buf, x_off, out_buf, out_off, rows, cols, kind, gs);
}
