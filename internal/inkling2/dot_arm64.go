//go:build arm64 && cgo

package inkling2

/*
#cgo CFLAGS: -O3 -march=armv8.2-a+dotprod+fp16
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float packed_value(const uint8_t *w, const uint8_t *s, int j, int kind,
                          const float *f8, const float *f4, const float *st) {
    if (kind == 0) { float v; memcpy(&v, w + (size_t)j * 4, 4); return v; }
    if (kind == 1) {
        uint16_t h;
        memcpy(&h, w + (size_t)j * 2, 2);
        uint32_t b = (uint32_t)h << 16;
        float v;
        memcpy(&v, &b, 4);
        return v;
    }
    if (kind == 2) {
        float scale = f8[s[j / 16]];
        return f4[(w[j / 2] >> ((j & 1) * 4)) & 15] * scale;
    }
    float scale = st[s[j / 32]];
    return f8[w[j]] * scale;
}

static inline float16x8_t fp8x8(uint16x8_t b) {
    uint16x8_t mag = vandq_u16(b, vdupq_n_u16(127));
    uint16x8_t normal = vaddq_u16(vshlq_n_u16(mag, 7), vdupq_n_u16(8u << 10));
    const uint8x16_t subbytes = {0, 0, 0, 0x18, 0, 0x1c, 0, 0x1e, 0, 0x20, 0, 0x21, 0, 0x22, 0, 0x23};
    uint16x8_t indices = vaddq_u16(vmulq_n_u16(mag, 0x202), vdupq_n_u16(0x100));
    uint16x8_t sub = vreinterpretq_u16_u8(vqtbl1q_u8(subbytes, vreinterpretq_u8_u16(indices)));
    uint16x8_t bits = vbslq_u16(vcltq_u16(mag, vdupq_n_u16(8)), sub, normal);
    return vreinterpretq_f16_u16(vorrq_u16(bits, vshlq_n_u16(vandq_u16(b, vdupq_n_u16(128)), 8)));
}

static void bf16_matvec_range(const uint8_t *raw, const float *x, float *out, int r0, int r1, int cols) {
    size_t stride = (size_t)cols * 2;
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint16_t *w0 = (const uint16_t *)(raw + (size_t)r * stride);
        const uint16_t *w1 = (const uint16_t *)(raw + (size_t)(r + 1) * stride);
        const uint16_t *w2 = (const uint16_t *)(raw + (size_t)(r + 2) * stride);
        const uint16_t *w3 = (const uint16_t *)(raw + (size_t)(r + 3) * stride);
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
        float32x4_t b0 = a0, b1 = a0;
        float32x4_t c0 = a0, c1 = a0;
        float32x4_t d0 = a0, d1 = a0;
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            float32x4_t x0 = vld1q_f32(x + j);
            float32x4_t x1 = vld1q_f32(x + j + 4);

            uint16x8_t u0 = vld1q_u16(w0 + j);
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), x0);
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0), 16)), x1);

            uint16x8_t u1 = vld1q_u16(w1 + j);
            b0 = vfmaq_f32(b0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), x0);
            b1 = vfmaq_f32(b1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u1), 16)), x1);

            uint16x8_t u2 = vld1q_u16(w2 + j);
            c0 = vfmaq_f32(c0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u2), 16)), x0);
            c1 = vfmaq_f32(c1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u2), 16)), x1);

            uint16x8_t u3 = vld1q_u16(w3 + j);
            d0 = vfmaq_f32(d0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u3), 16)), x0);
            d1 = vfmaq_f32(d1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u3), 16)), x1);
        }
        float s0 = vaddvq_f32(vaddq_f32(a0, a1));
        float s1 = vaddvq_f32(vaddq_f32(b0, b1));
        float s2 = vaddvq_f32(vaddq_f32(c0, c1));
        float s3 = vaddvq_f32(vaddq_f32(d0, d1));
        for (; j < cols; j++) {
            float xv = x[j];
            uint32_t t0 = (uint32_t)w0[j] << 16, t1 = (uint32_t)w1[j] << 16, t2 = (uint32_t)w2[j] << 16, t3 = (uint32_t)w3[j] << 16;
            float f0, f1, f2, f3;
            memcpy(&f0, &t0, 4); memcpy(&f1, &t1, 4); memcpy(&f2, &t2, 4); memcpy(&f3, &t3, 4);
            s0 = fmaf(f0, xv, s0); s1 = fmaf(f1, xv, s1); s2 = fmaf(f2, xv, s2); s3 = fmaf(f3, xv, s3);
        }
        out[r] = s0; out[r + 1] = s1; out[r + 2] = s2; out[r + 3] = s3;
    }
    for (; r < r1; r++) {
        const uint16_t *w0 = (const uint16_t *)(raw + (size_t)r * stride);
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            uint16x8_t u0 = vld1q_u16(w0 + j);
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vld1q_f32(x + j));
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u0), 16)), vld1q_f32(x + j + 4));
        }
        float s0 = vaddvq_f32(vaddq_f32(a0, a1));
        for (; j < cols; j++) {
            uint32_t t0 = (uint32_t)w0[j] << 16; float f0; memcpy(&f0, &t0, 4);
            s0 = fmaf(f0, x[j], s0);
        }
        out[r] = s0;
    }
}

// Quantize x into per-32-element int8 blocks for ARM64 SDOT Q8_0.
static void quantize_x_q8_32(const float *x, int8_t *xq, float *xs, int cols) {
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m0 = vabsq_f32(vld1q_f32(xb));
        float32x4_t m1 = vabsq_f32(vld1q_f32(xb + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(xb + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(xb + 12));
        float32x4_t m4 = vabsq_f32(vld1q_f32(xb + 16));
        float32x4_t m5 = vabsq_f32(vld1q_f32(xb + 20));
        float32x4_t m6 = vabsq_f32(vld1q_f32(xb + 24));
        float32x4_t m7 = vabsq_f32(vld1q_f32(xb + 28));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)),
                                          vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7))));
        xs[b] = amax / 127.0f;
        float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int k = 0; k < 2; k++) {
            const float *xk = xb + k * 16;
            int16x8_t s01 = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xk), inv))),
                vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xk + 4), inv))));
            int16x8_t s23 = vcombine_s16(
                vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xk + 8), inv))),
                vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xk + 12), inv))));
            vst1q_s8(xq + b * 32 + k * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
    }
}

static void q8_0_matvec_range(const int8_t *raw, const uint16_t *scales, const float *x, float *out, int r0, int r1, int cols) {
    int nb = cols / 32;
    int8_t xq[4096];
    float xs[128];
    if (cols > 4096) return;
    quantize_x_q8_32(x, xq, xs, cols);
    const int32x4_t zero = vdupq_n_s32(0);
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const int8_t *w0 = raw + (size_t)r * cols;
        const int8_t *w1 = raw + (size_t)(r + 1) * cols;
        const int8_t *w2 = raw + (size_t)(r + 2) * cols;
        const int8_t *w3 = raw + (size_t)(r + 3) * cols;
        const uint16_t *s0 = scales + (size_t)r * nb;
        const uint16_t *s1 = scales + (size_t)(r + 1) * nb;
        const uint16_t *s2 = scales + (size_t)(r + 2) * nb;
        const uint16_t *s3 = scales + (size_t)(r + 3) * nb;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int b = 0; b < nb; b++) {
            int8x16_t xa = vld1q_s8(xq + b * 32);
            int8x16_t xb = vld1q_s8(xq + b * 32 + 16);
            float xsb = xs[b];
            __fp16 h0, h1, h2, h3;
            memcpy(&h0, s0 + b, 2); memcpy(&h1, s1 + b, 2); memcpy(&h2, s2 + b, 2); memcpy(&h3, s3 + b, 2);
            int32x4_t d0 = vdotq_s32(vdotq_s32(zero, vld1q_s8(w0 + b * 32), xa), vld1q_s8(w0 + b * 32 + 16), xb);
            int32x4_t d1 = vdotq_s32(vdotq_s32(zero, vld1q_s8(w1 + b * 32), xa), vld1q_s8(w1 + b * 32 + 16), xb);
            int32x4_t d2 = vdotq_s32(vdotq_s32(zero, vld1q_s8(w2 + b * 32), xa), vld1q_s8(w2 + b * 32 + 16), xb);
            int32x4_t d3 = vdotq_s32(vdotq_s32(zero, vld1q_s8(w3 + b * 32), xa), vld1q_s8(w3 + b * 32 + 16), xb);
            a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(d0), (float)h0 * xsb);
            a1 = vfmaq_n_f32(a1, vcvtq_f32_s32(d1), (float)h1 * xsb);
            a2 = vfmaq_n_f32(a2, vcvtq_f32_s32(d2), (float)h2 * xsb);
            a3 = vfmaq_n_f32(a3, vcvtq_f32_s32(d3), (float)h3 * xsb);
        }
        out[r] = vaddvq_f32(a0); out[r + 1] = vaddvq_f32(a1);
        out[r + 2] = vaddvq_f32(a2); out[r + 3] = vaddvq_f32(a3);
    }
    for (; r < r1; r++) {
        const int8_t *w0 = raw + (size_t)r * cols;
        const uint16_t *s0 = scales + (size_t)r * nb;
        float32x4_t a0 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            __fp16 h0; memcpy(&h0, s0 + b, 2);
            int32x4_t d0 = vdotq_s32(vdotq_s32(zero, vld1q_s8(w0 + b * 32), vld1q_s8(xq + b * 32)),
                                     vld1q_s8(w0 + b * 32 + 16), vld1q_s8(xq + b * 32 + 16));
            a0 = vfmaq_n_f32(a0, vcvtq_f32_s32(d0), (float)h0 * xs[b]);
        }
        out[r] = vaddvq_f32(a0);
    }
}

static void bf16_to_q8_0(const uint16_t *src, int8_t *dst, uint16_t *scales, int rows, int cols) {
    int nb = cols / 32;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)rows, dq, ^(size_t r) {
        const uint16_t *row = src + r * cols;
        int8_t *qrow = dst + r * cols;
        uint16_t *srow = scales + r * nb;
        for (int b = 0; b < nb; b++) {
            float buf[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) {
                uint32_t bits = (uint32_t)row[b * 32 + k] << 16;
                float v; memcpy(&v, &bits, 4);
                buf[k] = v;
                float av = fabsf(v);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
            __fp16 hd = (__fp16)d;
            memcpy(srow + b, &hd, 2);
            for (int k = 0; k < 32; k++) {
                int q = (int)roundf(buf[k] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                qrow[b * 32 + k] = (int8_t)q;
            }
        }
    });
}

// Quantize x into per-16-element int8 blocks for ARM64 SDOT NVFP4.
static void quantize_x_q8_16(const float *x, int8_t *xq, float *xs, int cols) {
    int nb = cols / 16;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 16;
        float32x4_t m0 = vabsq_f32(vld1q_f32(xb));
        float32x4_t m1 = vabsq_f32(vld1q_f32(xb + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(xb + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(xb + 12));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        float scale = amax / 127.0f;
        float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        xs[b] = scale;
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb), inv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + 4), inv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + 8), inv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + 12), inv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(xq + b * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
}

// Ultra-fast 4-row ARM64 SDOT NVFP4 kernel: 1 vdotq_s32 per 16 weights,
// pure vector FP32 accumulation (zero horizontal reductions in inner loop).
static void nvfp4_matvec_q8_range(const uint8_t *raw, const uint8_t *scales,
                                  const int8_t *xq, const float *xs, const float *x, float *out,
                                  int r0, int r1, int cols, float global_scale, const float *f8, const float *f4) {
    size_t stride = (size_t)(cols / 2);
    size_t sc = (size_t)((cols + 15) / 16);
    const int8x16_t lut = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint8x16_t mask15q = vdupq_n_u8(15);
    const uint8x8_t mask15 = vdup_n_u8(15);
    const int32x4_t zero_s32 = vdupq_n_s32(0);
    float gs05 = global_scale * 0.5f;
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *w0 = raw + (size_t)r * stride;
        const uint8_t *w1 = raw + (size_t)(r + 1) * stride;
        const uint8_t *w2 = raw + (size_t)(r + 2) * stride;
        const uint8_t *w3 = raw + (size_t)(r + 3) * stride;
        const uint8_t *s0 = scales + (size_t)r * sc;
        const uint8_t *s1 = scales + (size_t)(r + 1) * sc;
        const uint8_t *s2 = scales + (size_t)(r + 2) * sc;
        const uint8_t *s3 = scales + (size_t)(r + 3) * sc;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        int j = 0;
        for (; j + 32 <= cols; j += 32) {
            int8x16_t xa = vld1q_s8(xq + j);
            int8x16_t xb = vld1q_s8(xq + j + 16);
            int jb = j / 2, js = j / 16;
            float xsa = xs[js], xsb = xs[js + 1];

            #define DO_SDOT_32(W, S, ACC) do { \
                uint8x16_t p = vld1q_u8((W) + jb); \
                uint8x16_t lo_nib = vandq_u8(p, mask15q); \
                uint8x16_t hi_nib = vshrq_n_u8(p, 4); \
                int8x16_t qa = vqtbl1q_s8(lut, vzip1q_u8(lo_nib, hi_nib)); \
                int8x16_t qb = vqtbl1q_s8(lut, vzip2q_u8(lo_nib, hi_nib)); \
                int32x4_t da = vdotq_s32(zero_s32, qa, xa); \
                int32x4_t db = vdotq_s32(zero_s32, qb, xb); \
                ACC = vfmaq_n_f32(ACC, vcvtq_f32_s32(da), f8[(S)[js]] * xsa); \
                ACC = vfmaq_n_f32(ACC, vcvtq_f32_s32(db), f8[(S)[js + 1]] * xsb); \
            } while (0)

            DO_SDOT_32(w0, s0, acc0);
            DO_SDOT_32(w1, s1, acc1);
            DO_SDOT_32(w2, s2, acc2);
            DO_SDOT_32(w3, s3, acc3);
            #undef DO_SDOT_32
        }
        for (; j + 16 <= cols; j += 16) {
            int8x16_t xa = vld1q_s8(xq + j);
            int jb = j / 2, js = j / 16;
            float xsa = xs[js];
            #define DO_SDOT_16(W, S, ACC) do { \
                uint8x8_t p = vld1_u8((W) + jb); \
                uint8x8x2_t z = vzip_u8(vand_u8(p, mask15), vshr_n_u8(p, 4)); \
                int8x16_t qa = vqtbl1q_s8(lut, vcombine_u8(z.val[0], z.val[1])); \
                int32x4_t da = vdotq_s32(zero_s32, qa, xa); \
                ACC = vfmaq_n_f32(ACC, vcvtq_f32_s32(da), f8[(S)[js]] * xsa); \
            } while (0)
            DO_SDOT_16(w0, s0, acc0);
            DO_SDOT_16(w1, s1, acc1);
            DO_SDOT_16(w2, s2, acc2);
            DO_SDOT_16(w3, s3, acc3);
            #undef DO_SDOT_16
        }
        float sum0 = vaddvq_f32(acc0) * gs05;
        float sum1 = vaddvq_f32(acc1) * gs05;
        float sum2 = vaddvq_f32(acc2) * gs05;
        float sum3 = vaddvq_f32(acc3) * gs05;
        for (; j < cols; j++) {
            float xv = x[j];
            sum0 = fmaf(f4[(w0[j / 2] >> ((j & 1) * 4)) & 15] * f8[s0[j / 16]] * global_scale, xv, sum0);
            sum1 = fmaf(f4[(w1[j / 2] >> ((j & 1) * 4)) & 15] * f8[s1[j / 16]] * global_scale, xv, sum1);
            sum2 = fmaf(f4[(w2[j / 2] >> ((j & 1) * 4)) & 15] * f8[s2[j / 16]] * global_scale, xv, sum2);
            sum3 = fmaf(f4[(w3[j / 2] >> ((j & 1) * 4)) & 15] * f8[s3[j / 16]] * global_scale, xv, sum3);
        }
        out[r] = sum0; out[r + 1] = sum1; out[r + 2] = sum2; out[r + 3] = sum3;
    }
    for (; r < r1; r++) {
        const uint8_t *w0 = raw + (size_t)r * stride;
        const uint8_t *s0 = scales + (size_t)r * sc;
        float32x4_t acc0 = vdupq_n_f32(0);
        int j = 0;
        for (; j + 16 <= cols; j += 16) {
            uint8x8_t p = vld1_u8(w0 + j / 2);
            uint8x8x2_t z = vzip_u8(vand_u8(p, mask15), vshr_n_u8(p, 4));
            int8x16_t qa = vqtbl1q_s8(lut, vcombine_u8(z.val[0], z.val[1]));
            int32x4_t da = vdotq_s32(zero_s32, qa, vld1q_s8(xq + j));
            acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(da), f8[s0[j / 16]] * xs[j / 16]);
        }
        float sum0 = vaddvq_f32(acc0) * gs05;
        for (; j < cols; j++) {
            sum0 = fmaf(f4[(w0[j / 2] >> ((j & 1) * 4)) & 15] * f8[s0[j / 16]] * global_scale, x[j], sum0);
        }
        out[r] = sum0;
    }
}

static void nvfp4_matvec_range(const uint8_t *raw, const uint8_t *scales, const float *x, float *out,
                               int r0, int r1, int cols, float global_scale, const float *f8, const float *f4) {
    int8_t xq[4096];
    float xs[256];
    if (cols <= 4096) {
        quantize_x_q8_16(x, xq, xs, cols);
        nvfp4_matvec_q8_range(raw, scales, xq, xs, x, out, r0, r1, cols, global_scale, f8, f4);
        return;
    }
    size_t stride = (size_t)(cols / 2);
    size_t sc = (size_t)((cols + 15) / 16);
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = raw + (size_t)r * stride;
        const uint8_t *s0 = scales + (size_t)r * sc;
        float sum0 = 0.0f;
        for (int j = 0; j < cols; j++) {
            sum0 = fmaf(f4[(w0[j / 2] >> ((j & 1) * 4)) & 15] * f8[s0[j / 16]] * global_scale, x[j], sum0);
        }
        out[r] = sum0;
    }
}

static void mxfp8_matvec_range(const uint8_t *raw, const uint8_t *scales, const float *x, float *out,
                               int r0, int r1, int cols, const float *f8, const float *st) {
    size_t stride = (size_t)cols;
    size_t sc = (size_t)((cols + 31) / 32);
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const uint8_t *w0 = raw + (size_t)r * stride;
        const uint8_t *w1 = raw + (size_t)(r + 1) * stride;
        const uint8_t *s0 = scales + (size_t)r * sc;
        const uint8_t *s1 = scales + (size_t)(r + 1) * sc;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        int j = 0;
        for (; j + 32 <= cols; j += 32) {
            float32x4_t d0a = vdupq_n_f32(0), d0b = d0a, d1a = d0a, d1b = d0a;
            for (int k = 0; k < 32; k += 16) {
                float32x4_t x0 = vld1q_f32(x + j + k);
                float32x4_t x1 = vld1q_f32(x + j + k + 4);
                float32x4_t x2 = vld1q_f32(x + j + k + 8);
                float32x4_t x3 = vld1q_f32(x + j + k + 12);

                uint8x16_t q0 = vld1q_u8(w0 + j + k);
                float16x8_t fl0 = fp8x8(vmovl_u8(vget_low_u8(q0))), fh0 = fp8x8(vmovl_u8(vget_high_u8(q0)));
                d0a = vfmaq_f32(d0a, vcvt_f32_f16(vget_low_f16(fl0)), x0);
                d0b = vfmaq_f32(d0b, vcvt_f32_f16(vget_high_f16(fl0)), x1);
                d0a = vfmaq_f32(d0a, vcvt_f32_f16(vget_low_f16(fh0)), x2);
                d0b = vfmaq_f32(d0b, vcvt_f32_f16(vget_high_f16(fh0)), x3);

                uint8x16_t q1 = vld1q_u8(w1 + j + k);
                float16x8_t fl1 = fp8x8(vmovl_u8(vget_low_u8(q1))), fh1 = fp8x8(vmovl_u8(vget_high_u8(q1)));
                d1a = vfmaq_f32(d1a, vcvt_f32_f16(vget_low_f16(fl1)), x0);
                d1b = vfmaq_f32(d1b, vcvt_f32_f16(vget_high_f16(fl1)), x1);
                d1a = vfmaq_f32(d1a, vcvt_f32_f16(vget_low_f16(fh1)), x2);
                d1b = vfmaq_f32(d1b, vcvt_f32_f16(vget_high_f16(fh1)), x3);
            }
            acc0 = vfmaq_n_f32(acc0, vaddq_f32(d0a, d0b), st[s0[j / 32]]);
            acc1 = vfmaq_n_f32(acc1, vaddq_f32(d1a, d1b), st[s1[j / 32]]);
        }
        float sum0 = vaddvq_f32(acc0);
        float sum1 = vaddvq_f32(acc1);
        for (; j < cols; j++) {
            sum0 = fmaf(f8[w0[j]] * st[s0[j / 32]], x[j], sum0);
            sum1 = fmaf(f8[w1[j]] * st[s1[j / 32]], x[j], sum1);
        }
        out[r] = sum0; out[r + 1] = sum1;
    }
    for (; r < r1; r++) {
        const uint8_t *w0 = raw + (size_t)r * stride;
        const uint8_t *s0 = scales + (size_t)r * sc;
        float32x4_t acc0 = vdupq_n_f32(0);
        int j = 0;
        for (; j + 32 <= cols; j += 32) {
            float32x4_t d0a = vdupq_n_f32(0), d0b = d0a;
            for (int k = 0; k < 32; k += 16) {
                uint8x16_t q0 = vld1q_u8(w0 + j + k);
                float16x8_t fl0 = fp8x8(vmovl_u8(vget_low_u8(q0))), fh0 = fp8x8(vmovl_u8(vget_high_u8(q0)));
                d0a = vfmaq_f32(d0a, vcvt_f32_f16(vget_low_f16(fl0)), vld1q_f32(x + j + k));
                d0b = vfmaq_f32(d0b, vcvt_f32_f16(vget_high_f16(fl0)), vld1q_f32(x + j + k + 4));
                d0a = vfmaq_f32(d0a, vcvt_f32_f16(vget_low_f16(fh0)), vld1q_f32(x + j + k + 8));
                d0b = vfmaq_f32(d0b, vcvt_f32_f16(vget_high_f16(fh0)), vld1q_f32(x + j + k + 12));
            }
            acc0 = vfmaq_n_f32(acc0, vaddq_f32(d0a, d0b), st[s0[j / 32]]);
        }
        float sum0 = vaddvq_f32(acc0);
        for (; j < cols; j++) sum0 = fmaf(f8[w0[j]] * st[s0[j / 32]], x[j], sum0);
        out[r] = sum0;
    }
}

// Parallel single-vector matvec using macOS Grand Central Dispatch (ONE CGO call!).
static void packed_matvec_gcd(const uint8_t *raw, const uint8_t *scales,
                              const float *x, float *out,
                              int rows, int cols, int kind, float global_scale,
                              const float *f8, const float *f4, const float *st) {
    int chunk = rows >= 16384 ? 1024 : 64;
    int blocks = (rows + chunk - 1) / chunk;
    if (blocks <= 1 || (size_t)rows * (size_t)cols < 524288) {
        if (kind == 1) { bf16_matvec_range(raw, x, out, 0, rows, cols); return; }
        if (kind == 2) { nvfp4_matvec_range(raw, scales, x, out, 0, rows, cols, global_scale, f8, f4); return; }
        if (kind == 3) { mxfp8_matvec_range(raw, scales, x, out, 0, rows, cols, f8, st); return; }
        if (kind == 4) { q8_0_matvec_range((const int8_t *)raw, (const uint16_t *)scales, x, out, 0, rows, cols); return; }
    }
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)blocks, q, ^(size_t b) {
        int r0 = (int)b * chunk;
        int r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;
        if (kind == 1) bf16_matvec_range(raw, x, out, r0, r1, cols);
        else if (kind == 2) nvfp4_matvec_range(raw, scales, x, out, r0, r1, cols, global_scale, f8, f4);
        else if (kind == 3) mxfp8_matvec_range(raw, scales, x, out, r0, r1, cols, f8, st);
        else if (kind == 4) q8_0_matvec_range((const int8_t *)raw, (const uint16_t *)scales, x, out, r0, r1, cols);
    });
}

// Execute k pinned experts in ONE CGO call via GCD!
typedef struct {
    const uint8_t *raw;
    const uint8_t *scales;
    const float *x;
    float *out;
    int rows;
    int cols;
    int kind;
    float global_scale;
} MatJob;

static void run_mat_jobs_gcd(const MatJob *jobs, int n_jobs, const float *f8, const float *f4, const float *st) {
    int chunk = 256;
    int total_blocks = 0;
    int offsets[32];
    int8_t xq_buf[32 * 4096];
    float xs_buf[32 * 256];
    for (int i = 0; i < n_jobs; i++) {
        offsets[i] = total_blocks;
        total_blocks += (jobs[i].rows + chunk - 1) / chunk;
        if (jobs[i].kind == 2 && jobs[i].cols <= 4096) {
            // Reuse quantization if same x pointer as previous job (e.g. all 8 W13 experts!).
            if (i > 0 && jobs[i].x == jobs[i - 1].x && jobs[i].cols == jobs[i - 1].cols && jobs[i - 1].kind == 2) {
                memcpy(xq_buf + i * 4096, xq_buf + (i - 1) * 4096, (size_t)jobs[i].cols);
                memcpy(xs_buf + i * 256, xs_buf + (i - 1) * 256, (size_t)(jobs[i].cols / 16) * sizeof(float));
            } else {
                quantize_x_q8_16(jobs[i].x, xq_buf + i * 4096, xs_buf + i * 256, jobs[i].cols);
            }
        }
    }
    const int *off_ptr = offsets;
    const int8_t *xq_ptr = xq_buf;
    const float *xs_ptr = xs_buf;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)total_blocks, q, ^(size_t b) {
        int bi = (int)b;
        int ji = n_jobs - 1;
        for (int i = 0; i < n_jobs - 1; i++) {
            if (bi < off_ptr[i + 1]) { ji = i; break; }
        }
        const MatJob *jb = &jobs[ji];
        int r0 = (bi - off_ptr[ji]) * chunk;
        int r1 = r0 + chunk;
        if (r1 > jb->rows) r1 = jb->rows;
        if (jb->kind == 1) bf16_matvec_range(jb->raw, jb->x, jb->out, r0, r1, jb->cols);
        else if (jb->kind == 2 && jb->cols <= 4096) nvfp4_matvec_q8_range(jb->raw, jb->scales, xq_ptr + ji * 4096, xs_ptr + ji * 256, jb->x, jb->out, r0, r1, jb->cols, jb->global_scale, f8, f4);
        else if (jb->kind == 2) nvfp4_matvec_range(jb->raw, jb->scales, jb->x, jb->out, r0, r1, jb->cols, jb->global_scale, f8, f4);
        else if (jb->kind == 3) mxfp8_matvec_range(jb->raw, jb->scales, jb->x, jb->out, r0, r1, jb->cols, f8, st);
        else if (jb->kind == 4) q8_0_matvec_range((const int8_t *)jb->raw, (const uint16_t *)jb->scales, jb->x, jb->out, r0, r1, jb->cols);
    });
}

// Vectorized NEON BF16 attention across all heads using GCD (eliminates Go pool contention!).
static void bf16_attn_step_gcd(const float *q, const float *r, const float *sinks,
                               const float *rel_proj, int rel_limit, int d_rel,
                               const uint16_t *k_cache, const uint16_t *v_cache,
                               float *out, int heads, int kv_heads, int head_dim,
                               int is_swa, int window, int pos, int start_pos, float inv_sqrt_d) {
    int n_ctx = pos - start_pos + 1;
    int kv_group = heads / kv_heads;
    int kv_dim = kv_heads * head_dim;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)heads, dq, ^(size_t bh) {
        int h = (int)bh;
        int kvh = h / kv_group;
        const float *qh = q + h * head_dim;
        const float *rh = r + h * d_rel;
        float sink = sinks[h];
        float stack_scores[4096];
        float *scores = n_ctx <= 4096 ? stack_scores : (float *)malloc((size_t)n_ctx * sizeof(float));
        float mx = 0.0f; // zero_sink = 0.0
        for (int idx = 0; idx < n_ctx; idx++) {
            int kp_pos = start_pos + idx;
            int slot = is_swa ? (kp_pos % window) : kp_pos;
            const uint16_t *kk = k_cache + (size_t)slot * kv_dim + kvh * head_dim;
            float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
            int d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                uint16x8_t u = vld1q_u16(kk + d);
                a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vld1q_f32(qh + d));
                a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16)), vld1q_f32(qh + d + 4));
            }
            float dot = vaddvq_f32(vaddq_f32(a0, a1));
            for (; d < head_dim; d++) {
                uint32_t bits = (uint32_t)kk[d] << 16; float kf; memcpy(&kf, &bits, 4);
                dot = fmaf(qh[d], kf, dot);
            }
            int dist = pos - kp_pos;
            float rel_bias = 0.0f;
            if (dist < rel_limit) {
                const float *rp = rel_proj + dist * d_rel;
                float32x4_t ra = vdupq_n_f32(0);
                int rd = 0;
                for (; rd + 4 <= d_rel; rd += 4) {
                    ra = vfmaq_f32(ra, vld1q_f32(rh + rd), vld1q_f32(rp + rd));
                }
                rel_bias = vaddvq_f32(ra);
                for (; rd < d_rel; rd++) rel_bias = fmaf(rh[rd], rp[rd], rel_bias);
            }
            float sc = dot * inv_sqrt_d + rel_bias - sink;
            scores[idx] = sc;
            if (sc > mx) mx = sc;
        }
        float den = expf(0.0f - mx);
        float *out_h = out + h * head_dim;
        memset(out_h, 0, (size_t)head_dim * sizeof(float));
        for (int idx = 0; idx < n_ctx; idx++) {
            float p = expf(scores[idx] - mx);
            den += p;
            int kp_pos = start_pos + idx;
            int slot = is_swa ? (kp_pos % window) : kp_pos;
            const uint16_t *vv = v_cache + (size_t)slot * kv_dim + kvh * head_dim;
            float32x4_t vp = vdupq_n_f32(p);
            int d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                uint16x8_t u = vld1q_u16(vv + d);
                float32x4_t o0 = vld1q_f32(out_h + d);
                float32x4_t o1 = vld1q_f32(out_h + d + 4);
                o0 = vfmaq_f32(o0, vp, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)));
                o1 = vfmaq_f32(o1, vp, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16)));
                vst1q_f32(out_h + d, o0);
                vst1q_f32(out_h + d + 4, o1);
            }
            for (; d < head_dim; d++) {
                uint32_t bits = (uint32_t)vv[d] << 16; float vf; memcpy(&vf, &bits, 4);
                out_h[d] = fmaf(p, vf, out_h[d]);
            }
        }
        float inv_den = 1.0f / den;
        float32x4_t vid = vdupq_n_f32(inv_den);
        int d = 0;
        for (; d + 4 <= head_dim; d += 4) {
            vst1q_f32(out_h + d, vmulq_f32(vld1q_f32(out_h + d), vid));
        }
        for (; d < head_dim; d++) out_h[d] *= inv_den;
        if (scores != stack_scores) free(scores);
    });
}

static void neon_rms_norm(float *dst, const float *x, const float *w, int n, float eps) {
    float32x4_t acc = vdupq_n_f32(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, v, v);
    }
    float ss = vaddvq_f32(acc);
    for (; i < n; i++) ss = fmaf(x[i], x[i], ss);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    if (w) {
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
        }
        for (; i < n; i++) dst[i] = x[i] * inv * w[i];
    } else {
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(x + i), vinv));
        }
        for (; i < n; i++) dst[i] = x[i] * inv;
    }
}

static void c_loop_ctrl_combine(const float *cur, const float *msg, const float *gain, const float *forget, float *out, int n) {
    for (int i = 0; i < n; i++) {
        float g = tanhf(gain[i]);
        float f = tanhf(forget[i]);
        out[i] = (1.0f - f) * cur[i] + g * msg[i];
    }
}

static void c_loop_ctrl_apply(const float *cur, const float *msg,
                              const uint8_t *down_raw, const uint8_t *gain_raw, const uint8_t *forget_raw,
                              float *out, int dim, int rank, float eps) {
    float gate_in[8192];
    float gate[256];
    float gain[4096];
    float forget[4096];
    neon_rms_norm(gate_in, cur, NULL, dim, eps);
    neon_rms_norm(gate_in + dim, msg, NULL, dim, eps);
    bf16_matvec_range(down_raw, gate_in, gate, 0, rank, 2 * dim);
    const float *gp = gate;
    float *gain_p = gain, *forget_p = forget;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(4, dq, ^(size_t b) {
        if (b < 2) {
            int r0 = (int)b * (dim / 2);
            int r1 = b == 0 ? (dim / 2) : dim;
            bf16_matvec_range(gain_raw, gp, gain_p, r0, r1, rank);
        } else {
            int r0 = (int)(b - 2) * (dim / 2);
            int r1 = b == 2 ? (dim / 2) : dim;
            bf16_matvec_range(forget_raw, gp, forget_p, r0, r1, rank);
        }
    });
    c_loop_ctrl_combine(cur, msg, gain, forget, out, dim);
}

static void c_attn_res_mix(const float **states, int n_states, const float **queries, int n_q,
                           float *outs_flat, int dim, float eps) {
    float normed[16 * 4096];
    for (int s = 0; s < n_states; s++) {
        neon_rms_norm(normed + s * dim, states[s], NULL, dim, eps);
    }
    float scale = 1.0f / sqrtf((float)dim);
    for (int qi = 0; qi < n_q; qi++) {
        const float *q = queries[qi];
        float scores[16];
        float mx = -1e30f;
        for (int s = 0; s < n_states; s++) {
            const float *st = normed + s * dim;
            float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
            int d = 0;
            for (; d + 8 <= dim; d += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(st + d), vld1q_f32(q + d));
                a1 = vfmaq_f32(a1, vld1q_f32(st + d + 4), vld1q_f32(q + d + 4));
            }
            float dot = vaddvq_f32(vaddq_f32(a0, a1));
            for (; d < dim; d++) dot = fmaf(st[d], q[d], dot);
            float sc = dot * scale;
            scores[s] = sc;
            if (sc > mx) mx = sc;
        }
        float den = 0.0f;
        for (int s = 0; s < n_states; s++) {
            scores[s] = expf(scores[s] - mx);
            den += scores[s];
        }
        float inv_den = 1.0f / den;
        float *out = outs_flat + qi * dim;
        memset(out, 0, (size_t)dim * sizeof(float));
        for (int s = 0; s < n_states; s++) {
            float32x4_t vw = vdupq_n_f32(scores[s] * inv_den);
            const float *st = normed + s * dim;
            int d = 0;
            for (; d + 4 <= dim; d += 4) {
                vst1q_f32(out + d, vfmaq_f32(vld1q_f32(out + d), vw, vld1q_f32(st + d)));
            }
            for (; d < dim; d++) out[d] = fmaf(scores[s] * inv_den, st[d], out[d]);
        }
    }
}

static void c_softcap_gcd(float *logits, int n, float cap) {
    float inv_cap = 1.0f / cap;
    int chunk = 16384;
    int blocks = (n + chunk - 1) / chunk;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)blocks, dq, ^(size_t b) {
        int i0 = (int)b * chunk;
        int i1 = i0 + chunk;
        if (i1 > n) i1 = n;
        for (int i = i0; i < i1; i++) {
            logits[i] = cap * tanhf(logits[i] * inv_cap);
        }
    });
}

// Q4_0 block: 2 bytes fp16 scale + 16 bytes (32 nibbles: lo=0..15, hi=16..31), signed (nibble - 8).
static void q4_encode_f32(const float *src, uint8_t *dst, int n) {
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        const float *x = src + b * 32;
        float32x4_t m0 = vabsq_f32(vld1q_f32(x));
        float32x4_t m1 = vabsq_f32(vld1q_f32(x + 4));
        float32x4_t m2 = vabsq_f32(vld1q_f32(x + 8));
        float32x4_t m3 = vabsq_f32(vld1q_f32(x + 12));
        float32x4_t m4 = vabsq_f32(vld1q_f32(x + 16));
        float32x4_t m5 = vabsq_f32(vld1q_f32(x + 20));
        float32x4_t m6 = vabsq_f32(vld1q_f32(x + 24));
        float32x4_t m7 = vabsq_f32(vld1q_f32(x + 28));
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)),
                                          vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7))));
        float d = amax / 7.0f;
        float id = d > 0.0f ? (1.0f / d) : 0.0f;
        __fp16 hd = (__fp16)d;
        memcpy(dst + b * 18, &hd, 2);
        uint8_t *qs = dst + b * 18 + 2;
        for (int j = 0; j < 16; j++) {
            int v0 = (int)roundf(x[j] * id) + 8;
            int v1 = (int)roundf(x[j + 16] * id) + 8;
            if (v0 < 0) v0 = 0; else if (v0 > 15) v0 = 15;
            if (v1 < 0) v1 = 0; else if (v1 > 15) v1 = 15;
            qs[j] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

static void q4_attn_step_gcd(const float *q, const float *r, const float *sinks,
                             const float *rel_proj, int rel_limit, int d_rel,
                             const uint8_t *k_cache, const uint8_t *v_cache,
                             float *out, int heads, int kv_heads, int head_dim,
                             int pos, int start_pos, float inv_sqrt_d) {
    int n_ctx = pos - start_pos + 1;
    int kv_group = heads / kv_heads;
    int nb = head_dim / 32;
    int head_bytes = nb * 18;
    int kv_stride = kv_heads * head_bytes;
    const uint8x16_t mask15 = vdupq_n_u8(15);
    const int8x16_t eight = vdupq_n_s8(8);

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)heads, dq, ^(size_t bh) {
        int h = (int)bh;
        int kvh = h / kv_group;
        const float *qh = q + h * head_dim;
        const float *rh = r + h * d_rel;
        float sink = sinks[h];
        int8_t qq[256];
        float qsc[8];
        for (int b = 0; b < nb; b++) {
            const float *qb = qh + b * 32;
            float32x4_t m0 = vabsq_f32(vld1q_f32(qb));
            float32x4_t m1 = vabsq_f32(vld1q_f32(qb + 4));
            float32x4_t m2 = vabsq_f32(vld1q_f32(qb + 8));
            float32x4_t m3 = vabsq_f32(vld1q_f32(qb + 12));
            float32x4_t m4 = vabsq_f32(vld1q_f32(qb + 16));
            float32x4_t m5 = vabsq_f32(vld1q_f32(qb + 20));
            float32x4_t m6 = vabsq_f32(vld1q_f32(qb + 24));
            float32x4_t m7 = vabsq_f32(vld1q_f32(qb + 28));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)),
                                              vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7))));
            qsc[b] = amax / 127.0f;
            float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (int k = 0; k < 2; k++) {
                const float *qk = qb + k * 16;
                int16x8_t s01 = vcombine_s16(
                    vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(qk), inv))),
                    vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(qk + 4), inv))));
                int16x8_t s23 = vcombine_s16(
                    vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(qk + 8), inv))),
                    vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(qk + 12), inv))));
                vst1q_s8(qq + b * 32 + k * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            }
        }
        const int32x4_t zero_s32 = vdupq_n_s32(0);
        float stack_scores[4096];
        float *scores = n_ctx <= 4096 ? stack_scores : (float *)malloc((size_t)n_ctx * sizeof(float));
        float mx = 0.0f;
        for (int idx = 0; idx < n_ctx; idx++) {
            int kp_pos = start_pos + idx;
            const uint8_t *kk = k_cache + (size_t)kp_pos * kv_stride + kvh * head_bytes;
            float dot = 0.0f;
            for (int b = 0; b < nb; b++) {
                __fp16 hd;
                memcpy(&hd, kk + b * 18, 2);
                uint8x16_t qs = vld1q_u8(kk + b * 18 + 2);
                int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask15)), eight);
                int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), eight);
                int32x4_t d = vdotq_s32(zero_s32, lo, vld1q_s8(qq + b * 32));
                d = vdotq_s32(d, hi, vld1q_s8(qq + b * 32 + 16));
                dot += (float)vaddvq_s32(d) * ((float)hd * qsc[b]);
            }
            int dist = pos - kp_pos;
            float rel_bias = 0.0f;
            if (dist < rel_limit) {
                const float *rp = rel_proj + dist * d_rel;
                float32x4_t ra = vdupq_n_f32(0);
                int rd = 0;
                for (; rd + 4 <= d_rel; rd += 4) {
                    ra = vfmaq_f32(ra, vld1q_f32(rh + rd), vld1q_f32(rp + rd));
                }
                rel_bias = vaddvq_f32(ra);
                for (; rd < d_rel; rd++) rel_bias = fmaf(rh[rd], rp[rd], rel_bias);
            }
            float sc = dot * inv_sqrt_d + rel_bias - sink;
            scores[idx] = sc;
            if (sc > mx) mx = sc;
        }
        float den = expf(0.0f - mx);
        float *out_h = out + h * head_dim;
        memset(out_h, 0, (size_t)head_dim * sizeof(float));
        for (int idx = 0; idx < n_ctx; idx++) {
            float p = expf(scores[idx] - mx);
            den += p;
            int kp_pos = start_pos + idx;
            const uint8_t *vv = v_cache + (size_t)kp_pos * kv_stride + kvh * head_bytes;
            for (int b = 0; b < nb; b++) {
                __fp16 hd;
                memcpy(&hd, vv + b * 18, 2);
                float32x4_t ps = vdupq_n_f32(p * (float)hd);
                uint8x16_t qs = vld1q_u8(vv + b * 18 + 2);
                int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask15)), eight);
                int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), eight);
                int16x8_t l0 = vmovl_s8(vget_low_s8(lo)), l1 = vmovl_s8(vget_high_s8(lo));
                int16x8_t h0 = vmovl_s8(vget_low_s8(hi)), h1 = vmovl_s8(vget_high_s8(hi));
                float *ob = out_h + b * 32;
                vst1q_f32(ob,      vfmaq_f32(vld1q_f32(ob),      ps, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0)))));
                vst1q_f32(ob + 4,  vfmaq_f32(vld1q_f32(ob + 4),  ps, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0)))));
                vst1q_f32(ob + 8,  vfmaq_f32(vld1q_f32(ob + 8),  ps, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1)))));
                vst1q_f32(ob + 12, vfmaq_f32(vld1q_f32(ob + 12), ps, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1)))));
                vst1q_f32(ob + 16, vfmaq_f32(vld1q_f32(ob + 16), ps, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0)))));
                vst1q_f32(ob + 20, vfmaq_f32(vld1q_f32(ob + 20), ps, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0)))));
                vst1q_f32(ob + 24, vfmaq_f32(vld1q_f32(ob + 24), ps, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1)))));
                vst1q_f32(ob + 28, vfmaq_f32(vld1q_f32(ob + 28), ps, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1)))));
            }
        }
        float inv_den = 1.0f / den;
        float32x4_t vid = vdupq_n_f32(inv_den);
        int d = 0;
        for (; d + 4 <= head_dim; d += 4) {
            vst1q_f32(out_h + d, vmulq_f32(vld1q_f32(out_h + d), vid));
        }
        for (; d < head_dim; d++) out_h[d] *= inv_den;
        if (scores != stack_scores) free(scores);
    });
}

static void packed_matvec(const uint8_t *raw, const uint8_t *scales,
                          const float *x, float *out,
                          const float *x2, float *out2,
                          const float *x3, float *out3,
                          int rows, int cols, int kind, float global_scale,
                          const float *f8, const float *f4, const float *st) {
    if (kind >= 1 && kind <= 4) {
        const float *xs[3] = {x, x2, x3};
        float *outs[3] = {out, out2, out3};
        for (int i = 0; i < 3; i++) {
            if (!xs[i]) continue;
            if (kind == 1) bf16_matvec_range(raw, xs[i], outs[i], 0, rows, cols);
            else if (kind == 2) nvfp4_matvec_range(raw, scales, xs[i], outs[i], 0, rows, cols, global_scale, f8, f4);
            else if (kind == 3) mxfp8_matvec_range(raw, scales, xs[i], outs[i], 0, rows, cols, f8, st);
            else q8_0_matvec_range((const int8_t *)raw, (const uint16_t *)scales, xs[i], outs[i], 0, rows, cols);
        }
        return;
    }
    int stride = kind == 0 ? cols * 4 : kind == 1 ? cols * 2 : kind == 2 ? cols / 2 : cols;
    int sc = kind == 2 ? (cols + 15) / 16 : (cols + 31) / 32;
    for (int r = 0; r < rows; r++) {
        const uint8_t *w = raw + (size_t)r * stride;
        const uint8_t *s = kind >= 2 ? scales + (size_t)r * sc : NULL;
        float sum = 0, sum2 = 0, sum3 = 0;
        for (int j = 0; j < cols; j++) {
            float weight = packed_value(w, s, j, kind, f8, f4, st);
            sum = fmaf(weight, x[j], sum);
            if (x2) sum2 = fmaf(weight, x2[j], sum2);
            if (x3) sum3 = fmaf(weight, x3[j], sum3);
        }
        if (kind == 2) {
            sum *= global_scale;
            if (x2) sum2 *= global_scale;
            if (x3) sum3 *= global_scale;
        }
        out[r] = sum;
        if (x2) out2[r] = sum2;
        if (x3) out3[r] = sum3;
    }
}

static void c_l2_clip(float *x, const float *scale, int n_heads, int head_dim, float threshold) {
    for (int h = 0; h < n_heads; h++) {
        float *xh = x + h * head_dim;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int d = 0;
        if (scale) {
            const float *sh = scale + h * head_dim;
            for (; d + 3 < head_dim; d += 4) {
                float32x4_t v = vmulq_f32(vld1q_f32(xh + d), vld1q_f32(sh + d));
                vst1q_f32(xh + d, v);
                vsum = vfmaq_f32(vsum, v, v);
            }
            float sum = vaddvq_f32(vsum);
            for (; d < head_dim; d++) {
                float v = xh[d] * sh[d];
                xh[d] = v;
                sum += v * v;
            }
            float norm = sqrtf(sum);
            if (norm > threshold) {
                float s = threshold / norm;
                float32x4_t vs = vdupq_n_f32(s);
                for (d = 0; d + 3 < head_dim; d += 4) {
                    vst1q_f32(xh + d, vmulq_f32(vld1q_f32(xh + d), vs));
                }
                for (; d < head_dim; d++) xh[d] *= s;
            }
        } else {
            for (; d + 3 < head_dim; d += 4) {
                float32x4_t v = vld1q_f32(xh + d);
                vsum = vfmaq_f32(vsum, v, v);
            }
            float sum = vaddvq_f32(vsum);
            for (; d < head_dim; d++) {
                float v = xh[d];
                sum += v * v;
            }
            float norm = sqrtf(sum);
            if (norm > threshold) {
                float s = threshold / norm;
                float32x4_t vs = vdupq_n_f32(s);
                for (d = 0; d + 3 < head_dim; d += 4) {
                    vst1q_f32(xh + d, vmulq_f32(vld1q_f32(xh + d), vs));
                }
                for (; d < head_dim; d++) xh[d] *= s;
            }
        }
    }
}

static void c_sconv_step(float *out, const float *cur, const float *staticW, int staticTapMajor,
                         const float *dynTaps, float **hist, int ch, int K, int nHeads, float scale) {
    if (staticTapMajor) {
        int c = 0;
        for (; c + 3 < ch; c += 4) {
            float32x4_t acc = vmulq_f32(vld1q_f32(cur + c), vld1q_f32(staticW + c));
            for (int lag = 1; lag < K; lag++) {
                acc = vfmaq_f32(acc, vld1q_f32(hist[K - 1 - lag] + c), vld1q_f32(staticW + lag * ch + c));
            }
            vst1q_f32(out + c, acc);
        }
        for (; c < ch; c++) {
            float acc = cur[c] * staticW[c];
            for (int lag = 1; lag < K; lag++) {
                acc += hist[K - 1 - lag][c] * staticW[lag * ch + c];
            }
            out[c] = acc;
        }
    } else if (K == 4) {
        int c = 0;
        for (; c + 3 < ch; c += 4) {
            float32x4x4_t w = vld4q_f32(staticW + c * 4);
            float32x4_t acc = vmulq_f32(vld1q_f32(hist[0] + c), w.val[0]);
            acc = vfmaq_f32(acc, vld1q_f32(hist[1] + c), w.val[1]);
            acc = vfmaq_f32(acc, vld1q_f32(hist[2] + c), w.val[2]);
            acc = vfmaq_f32(acc, vld1q_f32(cur + c),     w.val[3]);
            vst1q_f32(out + c, acc);
        }
        for (; c < ch; c++) {
            float acc = hist[0][c] * staticW[c*4] + hist[1][c] * staticW[c*4+1] +
                        hist[2][c] * staticW[c*4+2] + cur[c] * staticW[c*4+3];
            out[c] = acc;
        }
    } else {
        for (int c = 0; c < ch; c++) {
            float acc = 0.0f;
            for (int tap = 0; tap < K - 1; tap++) {
                acc += hist[tap][c] * staticW[c * K + tap];
            }
            acc += cur[c] * staticW[c * K + (K - 1)];
            out[c] = acc;
        }
    }
    if (dynTaps) {
        int headDim = ch / nHeads;
        for (int h = 0; h < nHeads; h++) {
            int base = h * headDim;
            float32x4_t t0 = vdupq_n_f32(dynTaps[h * K]);
            int d = 0;
            for (; d + 3 < headDim; d += 4) {
                float32x4_t acc = vfmaq_f32(vld1q_f32(out + base + d), vld1q_f32(cur + base + d), t0);
                for (int lag = 1; lag < K; lag++) {
                    float32x4_t tl = vdupq_n_f32(dynTaps[h * K + lag]);
                    acc = vfmaq_f32(acc, vld1q_f32(hist[K - 1 - lag] + base + d), tl);
                }
                vst1q_f32(out + base + d, acc);
            }
            for (; d < headDim; d++) {
                float acc = out[base + d] + cur[base + d] * dynTaps[h * K];
                for (int lag = 1; lag < K; lag++) {
                    acc += hist[K - 1 - lag][base + d] * dynTaps[h * K + lag];
                }
                out[base + d] = acc;
            }
        }
    }
    float32x4_t vs = vdupq_n_f32(scale);
    int c = 0;
    for (; c + 3 < ch; c += 4) {
        float32x4_t sum = vaddq_f32(vld1q_f32(cur + c), vld1q_f32(out + c));
        vst1q_f32(out + c, vmulq_f32(sum, vs));
    }
    for (; c < ch; c++) {
        out[c] = (cur[c] + out[c]) * scale;
    }
    for (int i = 0; i < K - 2; i++) {
        memcpy(hist[i], hist[i + 1], (size_t)ch * sizeof(float));
    }
    memcpy(hist[K - 2], cur, (size_t)ch * sizeof(float));
}

static void c_sconv_step4(float *out, const float *cur, const float *staticW, int staticTapMajor,
                          const float *dynTaps, float *b0, float *b1, float *b2,
                          int ch, int nHeads, float scale) {
    float *hist[3] = {b0, b1, b2};
    c_sconv_step(out, cur, staticW, staticTapMajor, dynTaps, hist, ch, 4, nHeads, scale);
}
*/
import "C"
import (
	"runtime"
	"unsafe"
)

func packedMatTriple(kind int, globalScale float32, raw, scales []byte, cols int, x, out, x2, out2, x3, out3 []float32) {
	if len(out) == 0 {
		return
	}
	var sp *C.uint8_t
	if len(scales) > 0 {
		sp = (*C.uint8_t)(unsafe.Pointer(&scales[0]))
	}
	var xp2, op2 *C.float
	if len(x2) > 0 {
		xp2, op2 = (*C.float)(unsafe.Pointer(&x2[0])), (*C.float)(unsafe.Pointer(&out2[0]))
	}
	var xp3, op3 *C.float
	if len(x3) > 0 {
		xp3, op3 = (*C.float)(unsafe.Pointer(&x3[0])), (*C.float)(unsafe.Pointer(&out3[0]))
	}
	C.packed_matvec(
		(*C.uint8_t)(unsafe.Pointer(&raw[0])),
		sp,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		xp2, op2, xp3, op3,
		C.int(len(out)),
		C.int(cols),
		C.int(kind),
		C.float(globalScale),
		(*C.float)(unsafe.Pointer(&fp8Values[0])),
		(*C.float)(unsafe.Pointer(&e2m1[0])),
		(*C.float)(unsafe.Pointer(&ue8m0Values[0])),
	)
}

func packedMatVecParallel(kind int, globalScale float32, raw, scales []byte, cols int, x, out []float32) {
	if len(out) == 0 {
		return
	}
	var sp *C.uint8_t
	if len(scales) > 0 {
		sp = (*C.uint8_t)(unsafe.Pointer(&scales[0]))
	}
	C.packed_matvec_gcd(
		(*C.uint8_t)(unsafe.Pointer(&raw[0])),
		sp,
		(*C.float)(unsafe.Pointer(&x[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(len(out)),
		C.int(cols),
		C.int(kind),
		C.float(globalScale),
		(*C.float)(unsafe.Pointer(&fp8Values[0])),
		(*C.float)(unsafe.Pointer(&e2m1[0])),
		(*C.float)(unsafe.Pointer(&ue8m0Values[0])),
	)
}

type matBatchJob struct {
	m        *Matrix
	raw      []byte // optional override for freshly-read cold experts
	scales   []byte
	rawBuf   *SharedBuf
	scaleBuf *SharedBuf
	x        []float32
	out      []float32
}

// runPinnedBatch executes multiple Matrix MatVecs (pinned or raw override) on Metal GPU if large enough, else GCD.
func runPinnedBatch(jobs []matBatchJob) {
	if len(jobs) == 0 {
		return
	}
	var totalElems int
	for _, jb := range jobs {
		totalElems += jb.m.rows * jb.m.cols
	}
	if totalElems >= 3<<20 && metalRunBatch(jobs) {
		return
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	cjobs := (*[32]C.MatJob)(C.malloc(C.size_t(len(jobs)) * C.size_t(unsafe.Sizeof(C.MatJob{}))))
	defer C.free(unsafe.Pointer(cjobs))
	for n, jb := range jobs {
		raw, sc := jb.raw, jb.scales
		if raw == nil && jb.rawBuf != nil {
			raw, sc = jb.rawBuf.Bytes(), jb.scaleBuf.Bytes()
		}
		if raw == nil {
			jb.m.mu.RLock()
			raw, sc = jb.m.pinned, jb.m.pinScale
			jb.m.mu.RUnlock()
		}
		pinner.Pin(&raw[0])
		pinner.Pin(&jb.x[0])
		pinner.Pin(&jb.out[0])
		var sp *C.uint8_t
		if len(sc) > 0 {
			pinner.Pin(&sc[0])
			sp = (*C.uint8_t)(unsafe.Pointer(&sc[0]))
		}
		cjobs[n] = C.MatJob{
			raw:          (*C.uint8_t)(unsafe.Pointer(&raw[0])),
			scales:       sp,
			x:            (*C.float)(unsafe.Pointer(&jb.x[0])),
			out:          (*C.float)(unsafe.Pointer(&jb.out[0])),
			rows:         C.int(jb.m.rows),
			cols:         C.int(jb.m.cols),
			kind:         C.int(jb.m.kind),
			global_scale: C.float(jb.m.globalScale),
		}
	}
	C.run_mat_jobs_gcd(
		&cjobs[0],
		C.int(len(jobs)),
		(*C.float)(unsafe.Pointer(&fp8Values[0])),
		(*C.float)(unsafe.Pointer(&e2m1[0])),
		(*C.float)(unsafe.Pointer(&ue8m0Values[0])),
	)
}

func bf16AttnStep(q, r, sinks, relProj []float32, dRel int, kCache, vCache []uint16, out []float32,
	heads, kvHeads, headDim int, isSWA bool, window, pos, startPos int, invSqrtD float32) {
	swa := C.int(0)
	if isSWA {
		swa = 1
	}
	relLimit := len(relProj) / dRel
	var rp *C.float
	if len(relProj) > 0 {
		rp = (*C.float)(unsafe.Pointer(&relProj[0]))
	}
	C.bf16_attn_step_gcd(
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.float)(unsafe.Pointer(&r[0])),
		(*C.float)(unsafe.Pointer(&sinks[0])),
		rp,
		C.int(relLimit),
		C.int(dRel),
		(*C.uint16_t)(unsafe.Pointer(&kCache[0])),
		(*C.uint16_t)(unsafe.Pointer(&vCache[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(heads),
		C.int(kvHeads),
		C.int(headDim),
		swa,
		C.int(window),
		C.int(pos),
		C.int(startPos),
		C.float(invSqrtD),
	)
}

func q4EncodeF32(src []float32, dst []byte) {
	C.q4_encode_f32((*C.float)(unsafe.Pointer(&src[0])), (*C.uint8_t)(unsafe.Pointer(&dst[0])), C.int(len(src)))
}

func q4AttnStep(q, r, sinks, relProj []float32, dRel int, kCache, vCache []byte, out []float32,
	heads, kvHeads, headDim, pos, startPos int, invSqrtD float32) {
	relLimit := len(relProj) / dRel
	var rp *C.float
	if len(relProj) > 0 {
		rp = (*C.float)(unsafe.Pointer(&relProj[0]))
	}
	C.q4_attn_step_gcd(
		(*C.float)(unsafe.Pointer(&q[0])),
		(*C.float)(unsafe.Pointer(&r[0])),
		(*C.float)(unsafe.Pointer(&sinks[0])),
		rp,
		C.int(relLimit),
		C.int(dRel),
		(*C.uint8_t)(unsafe.Pointer(&kCache[0])),
		(*C.uint8_t)(unsafe.Pointer(&vCache[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(heads),
		C.int(kvHeads),
		C.int(headDim),
		C.int(pos),
		C.int(startPos),
		C.float(invSqrtD),
	)
}

func fastRMSNorm(dst, x, w []float32, eps float64) {
	var wp *C.float
	if len(w) > 0 {
		wp = (*C.float)(unsafe.Pointer(&w[0]))
	}
	C.neon_rms_norm((*C.float)(unsafe.Pointer(&dst[0])), (*C.float)(unsafe.Pointer(&x[0])), wp, C.int(len(x)), C.float(eps))
}

func fastLoopCtrlCombine(cur, msg, gain, forget, out []float32) {
	C.c_loop_ctrl_combine(
		(*C.float)(unsafe.Pointer(&cur[0])),
		(*C.float)(unsafe.Pointer(&msg[0])),
		(*C.float)(unsafe.Pointer(&gain[0])),
		(*C.float)(unsafe.Pointer(&forget[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(len(cur)),
	)
}

func fastLoopCtrlApply(c *LoopController, cur, msg, out []float32, eps float64) bool {
	if len(cur) > 2304 || c.Down.kind != KindBF16 || c.Gain.kind != KindBF16 || c.Forget.kind != KindBF16 {
		return false
	}
	c.Down.mu.RLock()
	dr := c.Down.pinned
	c.Down.mu.RUnlock()
	c.Gain.mu.RLock()
	gr := c.Gain.pinned
	c.Gain.mu.RUnlock()
	c.Forget.mu.RLock()
	fr := c.Forget.pinned
	c.Forget.mu.RUnlock()
	if dr == nil || gr == nil || fr == nil || c.Down.rows > 256 {
		return false
	}
	C.c_loop_ctrl_apply(
		(*C.float)(unsafe.Pointer(&cur[0])),
		(*C.float)(unsafe.Pointer(&msg[0])),
		(*C.uint8_t)(unsafe.Pointer(&dr[0])),
		(*C.uint8_t)(unsafe.Pointer(&gr[0])),
		(*C.uint8_t)(unsafe.Pointer(&fr[0])),
		(*C.float)(unsafe.Pointer(&out[0])),
		C.int(len(cur)),
		C.int(c.Down.rows),
		C.float(eps),
	)
	return true
}

func fastAttnResMix(blocks [][]float32, cur []float32, queries [][]float32, eps float64) ([][]float32, bool) {
	nStates := len(blocks) + 1
	dim := len(cur)
	if nStates > 8 || dim > 2304 || len(queries) > 8 {
		return nil, false
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	var sPtrs [16]*C.float
	for i, b := range blocks {
		pinner.Pin(&b[0])
		sPtrs[i] = (*C.float)(unsafe.Pointer(&b[0]))
	}
	pinner.Pin(&cur[0])
	sPtrs[len(blocks)] = (*C.float)(unsafe.Pointer(&cur[0]))
	var qPtrs [8]*C.float
	for i, q := range queries {
		pinner.Pin(&q[0])
		qPtrs[i] = (*C.float)(unsafe.Pointer(&q[0]))
	}
	flat := make([]float32, len(queries)*dim)
	C.c_attn_res_mix(&sPtrs[0], C.int(nStates), &qPtrs[0], C.int(len(queries)),
		(*C.float)(unsafe.Pointer(&flat[0])), C.int(dim), C.float(eps))
	outs := make([][]float32, len(queries))
	for i := range queries {
		outs[i] = flat[i*dim : (i+1)*dim]
	}
	return outs, true
}

func fastSoftcap(logits []float32, capVal float32) {
	C.c_softcap_gcd((*C.float)(unsafe.Pointer(&logits[0])), C.int(len(logits)), C.float(capVal))
}

func bf16ToQ8_0(src, dst, scales []byte, rows, cols int) {
	C.bf16_to_q8_0(
		(*C.uint16_t)(unsafe.Pointer(&src[0])),
		(*C.int8_t)(unsafe.Pointer(&dst[0])),
		(*C.uint16_t)(unsafe.Pointer(&scales[0])),
		C.int(rows),
		C.int(cols),
	)
}

func fastL2Clip(x, scale []float32, nHeads, headDim int, threshold float32) {
	var sp *C.float
	if len(scale) > 0 {
		sp = (*C.float)(unsafe.Pointer(&scale[0]))
	}
	C.c_l2_clip((*C.float)(unsafe.Pointer(&x[0])), sp, C.int(nHeads), C.int(headDim), C.float(threshold))
}

func fastSConvStep(out, cur, staticW []float32, staticTapMajor bool, dynTaps []float32, buf [][]float32, kernelSize, nHeads int, scale float32) bool {
	var dp *C.float
	if len(dynTaps) > 0 {
		dp = (*C.float)(unsafe.Pointer(&dynTaps[0]))
	}
	stm := C.int(0)
	if staticTapMajor {
		stm = 1
	}
	if kernelSize == 4 {
		C.c_sconv_step4(
			(*C.float)(unsafe.Pointer(&out[0])),
			(*C.float)(unsafe.Pointer(&cur[0])),
			(*C.float)(unsafe.Pointer(&staticW[0])),
			stm,
			dp,
			(*C.float)(unsafe.Pointer(&buf[0][0])),
			(*C.float)(unsafe.Pointer(&buf[1][0])),
			(*C.float)(unsafe.Pointer(&buf[2][0])),
			C.int(len(cur)),
			C.int(nHeads),
			C.float(scale),
		)
		return true
	}
	if kernelSize-1 > 8 {
		return false
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	var hPtrs [8]*C.float
	for i := 0; i < kernelSize-1; i++ {
		pinner.Pin(&buf[i][0])
		hPtrs[i] = (*C.float)(unsafe.Pointer(&buf[i][0]))
	}
	C.c_sconv_step(
		(*C.float)(unsafe.Pointer(&out[0])),
		(*C.float)(unsafe.Pointer(&cur[0])),
		(*C.float)(unsafe.Pointer(&staticW[0])),
		stm,
		dp,
		&hPtrs[0],
		C.int(len(cur)),
		C.int(kernelSize),
		C.int(nHeads),
		C.float(scale),
	)
	return true
}
