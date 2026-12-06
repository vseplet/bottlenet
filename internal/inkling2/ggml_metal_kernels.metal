struct GGMLMoeIndParams {
    int rows;
    int cols;
    int is_w2;
    int split_gate_up;
};

#define APPLY_SIGN4(g, s, sh) half4( \
    ((s) & (1 << ((sh)+0))) ? -(g).x : (g).x, \
    ((s) & (1 << ((sh)+1))) ? -(g).y : (g).y, \
    ((s) & (1 << ((sh)+2))) ? -(g).z : (g).z, \
    ((s) & (1 << ((sh)+3))) ? -(g).w : (g).w)

kernel void q2_0_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GGMLMoeIndParams &p [[buffer(4)]],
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
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 18;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j0 = (b << 6) + (sb << 4);
        device const uchar *b0 = w0 + (size_t)b * 18;
        float d0 = float(*(device const half *)b0);
        uchar4 q0 = *(device const uchar4 *)(b0 + 2 + sb * 4);
        half4 x0 = *(threadgroup const half4 *)(tg_x + j0);
        half4 x1 = *(threadgroup const half4 *)(tg_x + j0 + 4);
        half4 x2 = *(threadgroup const half4 *)(tg_x + j0 + 8);
        half4 x3 = *(threadgroup const half4 *)(tg_x + j0 + 12);
        half s0 = dot(half4((int)(q0.x & 3) - 1, (int)((q0.x >> 2) & 3) - 1, (int)((q0.x >> 4) & 3) - 1, (int)(q0.x >> 6) - 1), x0)
                + dot(half4((int)(q0.y & 3) - 1, (int)((q0.y >> 2) & 3) - 1, (int)((q0.y >> 4) & 3) - 1, (int)(q0.y >> 6) - 1), x1)
                + dot(half4((int)(q0.z & 3) - 1, (int)((q0.z >> 2) & 3) - 1, (int)((q0.z >> 4) & 3) - 1, (int)(q0.z >> 6) - 1), x2)
                + dot(half4((int)(q0.w & 3) - 1, (int)((q0.w >> 2) & 3) - 1, (int)((q0.w >> 4) & 3) - 1, (int)(q0.w >> 6) - 1), x3);
        acc0 = fma(float(s0), d0, acc0);
        if (has_r1) {
            device const uchar *b1 = w1 + (size_t)b * 18;
            float d1 = float(*(device const half *)b1);
            uchar4 q1 = *(device const uchar4 *)(b1 + 2 + sb * 4);
            half s1 = dot(half4((int)(q1.x & 3) - 1, (int)((q1.x >> 2) & 3) - 1, (int)((q1.x >> 4) & 3) - 1, (int)(q1.x >> 6) - 1), x0)
                    + dot(half4((int)(q1.y & 3) - 1, (int)((q1.y >> 2) & 3) - 1, (int)((q1.y >> 4) & 3) - 1, (int)(q1.y >> 6) - 1), x1)
                    + dot(half4((int)(q1.z & 3) - 1, (int)((q1.z >> 2) & 3) - 1, (int)((q1.z >> 4) & 3) - 1, (int)(q1.z >> 6) - 1), x2)
                    + dot(half4((int)(q1.w & 3) - 1, (int)((q1.w >> 2) & 3) - 1, (int)((q1.w >> 4) & 3) - 1, (int)(q1.w >> 6) - 1), x3);
            acc1 = fma(float(s1), d1, acc1);
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void ggml_nvfp4_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GGMLMoeIndParams &p [[buffer(4)]],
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
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 36;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j = (b << 6) + (sb << 4);
        half4 x0 = *(threadgroup const half4 *)(tg_x + j);
        half4 x1 = *(threadgroup const half4 *)(tg_x + j + 4);
        half4 x2 = *(threadgroup const half4 *)(tg_x + j + 8);
        half4 x3 = *(threadgroup const half4 *)(tg_x + j + 12);

        device const uchar *b0 = w0 + (size_t)b * 36;
        device const uchar *q0 = b0 + 4 + (sb << 3);
        uchar4 qa0 = *(device const uchar4 *)q0;
        uchar4 qb0 = *(device const uchar4 *)(q0 + 4);
        half4 dlo0 = half4(kE2M1_H[qa0.x & 15], kE2M1_H[qa0.y & 15], kE2M1_H[qa0.z & 15], kE2M1_H[qa0.w & 15]) * x0;
        dlo0 = fma(half4(kE2M1_H[qb0.x & 15], kE2M1_H[qb0.y & 15], kE2M1_H[qb0.z & 15], kE2M1_H[qb0.w & 15]), x1, dlo0);
        half4 dhi0 = half4(kE2M1_H[qa0.x >> 4], kE2M1_H[qa0.y >> 4], kE2M1_H[qa0.z >> 4], kE2M1_H[qa0.w >> 4]) * x2;
        dhi0 = fma(half4(kE2M1_H[qb0.x >> 4], kE2M1_H[qb0.y >> 4], kE2M1_H[qb0.z >> 4], kE2M1_H[qb0.w >> 4]), x3, dhi0);
        half4 ds0 = dlo0 + dhi0;
        acc0 = fma(float(ds0.x + ds0.y) + float(ds0.z + ds0.w), fp8_lut[b0[sb]], acc0);

        if (has_r1) {
            device const uchar *b1 = w1 + (size_t)b * 36;
            device const uchar *q1 = b1 + 4 + (sb << 3);
            uchar4 qa1 = *(device const uchar4 *)q1;
            uchar4 qb1 = *(device const uchar4 *)(q1 + 4);
            half4 dlo1 = half4(kE2M1_H[qa1.x & 15], kE2M1_H[qa1.y & 15], kE2M1_H[qa1.z & 15], kE2M1_H[qa1.w & 15]) * x0;
            dlo1 = fma(half4(kE2M1_H[qb1.x & 15], kE2M1_H[qb1.y & 15], kE2M1_H[qb1.z & 15], kE2M1_H[qb1.w & 15]), x1, dlo1);
            half4 dhi1 = half4(kE2M1_H[qa1.x >> 4], kE2M1_H[qa1.y >> 4], kE2M1_H[qa1.z >> 4], kE2M1_H[qa1.w >> 4]) * x2;
            dhi1 = fma(half4(kE2M1_H[qb1.x >> 4], kE2M1_H[qb1.y >> 4], kE2M1_H[qb1.z >> 4], kE2M1_H[qb1.w >> 4]), x3, dhi1);
            half4 ds1 = dlo1 + dhi1;
            acc1 = fma(float(ds1.x + ds1.y) + float(ds1.z + ds1.w), fp8_lut[b1[sb]], acc1);
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void iq2_xxs_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GGMLMoeIndParams &p [[buffer(4)]],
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
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 66;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);

        device const uchar *b0 = w0 + (size_t)b * 66;
        float d0 = float(*(device const half *)b0);
        device const uchar *q20 = b0 + 2 + ib32 * 8;
        uint aux32_0 = (uint)q20[4] | ((uint)q20[5] << 8) | ((uint)q20[6] << 16) | ((uint)q20[7] << 24);
        float db0 = d0 * (0.5f + float(aux32_0 >> 28)) * 0.25f;
        float s0 = 0.0f;
        for (int l = 0; l < 4; l++) {
            uchar gidx = q20[l];
            uchar signs = kSignsIQ2XS[(aux32_0 >> (7 * l)) & 127];
            int j = j0 + l * 8;
            half4 ga = half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]);
            half4 gb = half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]);
            s0 += float(dot(APPLY_SIGN4(ga, signs, 0), *(threadgroup const half4 *)(tg_x + j))) +
                  float(dot(APPLY_SIGN4(gb, signs, 4), *(threadgroup const half4 *)(tg_x + j + 4)));
        }
        acc0 = fma(s0, db0, acc0);

        if (has_r1) {
            device const uchar *b1 = w1 + (size_t)b * 66;
            float d1 = float(*(device const half *)b1);
            device const uchar *q21 = b1 + 2 + ib32 * 8;
            uint aux32_1 = (uint)q21[4] | ((uint)q21[5] << 8) | ((uint)q21[6] << 16) | ((uint)q21[7] << 24);
            float db1 = d1 * (0.5f + float(aux32_1 >> 28)) * 0.25f;
            float s1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                uchar gidx = q21[l];
                uchar signs = kSignsIQ2XS[(aux32_1 >> (7 * l)) & 127];
                int j = j0 + l * 8;
                half4 ga = half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]);
                half4 gb = half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]);
                s1 += float(dot(APPLY_SIGN4(ga, signs, 0), *(threadgroup const half4 *)(tg_x + j))) +
                      float(dot(APPLY_SIGN4(gb, signs, 4), *(threadgroup const half4 *)(tg_x + j + 4)));
            }
            acc1 = fma(s1, db1, acc1);
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void iq2_xs_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GGMLMoeIndParams &p [[buffer(4)]],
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
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 74;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);

        device const uchar *b0 = w0 + (size_t)b * 74;
        float d0 = float(*(device const half *)b0);
        uchar sc0 = b0[66 + ib32];
        float db00 = d0 * (0.5f + float(sc0 & 0xf)) * 0.25f;
        float db01 = d0 * (0.5f + float(sc0 >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            device const uchar *qp = b0 + 2 + (ib32 * 4 + l) * 2;
            ushort q2 = (ushort)qp[0] | ((ushort)qp[1] << 8);
            ushort gidx = q2 & 511;
            uchar signs = kSignsIQ2XS[q2 >> 9];
            int j = j0 + l * 8;
            half4 ga = half4(kIQ2XSGrid[gidx][0], kIQ2XSGrid[gidx][1], kIQ2XSGrid[gidx][2], kIQ2XSGrid[gidx][3]);
            half4 gb = half4(kIQ2XSGrid[gidx][4], kIQ2XSGrid[gidx][5], kIQ2XSGrid[gidx][6], kIQ2XSGrid[gidx][7]);
            float s = float(dot(APPLY_SIGN4(ga, signs, 0), *(threadgroup const half4 *)(tg_x + j))) +
                      float(dot(APPLY_SIGN4(gb, signs, 4), *(threadgroup const half4 *)(tg_x + j + 4)));
            acc0 = fma(s, (l < 2) ? db00 : db01, acc0);
        }

        if (has_r1) {
            device const uchar *b1 = w1 + (size_t)b * 74;
            float d1 = float(*(device const half *)b1);
            uchar sc1 = b1[66 + ib32];
            float db10 = d1 * (0.5f + float(sc1 & 0xf)) * 0.25f;
            float db11 = d1 * (0.5f + float(sc1 >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                device const uchar *qp = b1 + 2 + (ib32 * 4 + l) * 2;
                ushort q2 = (ushort)qp[0] | ((ushort)qp[1] << 8);
                ushort gidx = q2 & 511;
                uchar signs = kSignsIQ2XS[q2 >> 9];
                int j = j0 + l * 8;
                half4 ga = half4(kIQ2XSGrid[gidx][0], kIQ2XSGrid[gidx][1], kIQ2XSGrid[gidx][2], kIQ2XSGrid[gidx][3]);
                half4 gb = half4(kIQ2XSGrid[gidx][4], kIQ2XSGrid[gidx][5], kIQ2XSGrid[gidx][6], kIQ2XSGrid[gidx][7]);
                float s = float(dot(APPLY_SIGN4(ga, signs, 0), *(threadgroup const half4 *)(tg_x + j))) +
                          float(dot(APPLY_SIGN4(gb, signs, 4), *(threadgroup const half4 *)(tg_x + j + 4)));
                acc1 = fma(s, (l < 2) ? db10 : db11, acc1);
            }
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void iq2_s_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GGMLMoeIndParams &p [[buffer(4)]],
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
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 82;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);

        device const uchar *b0 = w0 + (size_t)b * 82;
        float d0 = float(*(device const half *)b0);
        uchar sc0 = b0[74 + ib32];
        uchar qh0 = b0[66 + ib32];
        float db00 = d0 * (0.5f + float(sc0 & 0xf)) * 0.25f;
        float db01 = d0 * (0.5f + float(sc0 >> 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)b0[2 + ib32 * 4 + l] | (((ushort)(qh0 >> (2 * l)) & 3) << 8);
            uchar signs = b0[34 + ib32 * 4 + l];
            int j = j0 + l * 8;
            half4 ga = half4(kIQ2SGrid[gidx][0], kIQ2SGrid[gidx][1], kIQ2SGrid[gidx][2], kIQ2SGrid[gidx][3]);
            half4 gb = half4(kIQ2SGrid[gidx][4], kIQ2SGrid[gidx][5], kIQ2SGrid[gidx][6], kIQ2SGrid[gidx][7]);
            float s = float(dot(APPLY_SIGN4(ga, signs, 0), *(threadgroup const half4 *)(tg_x + j))) +
                      float(dot(APPLY_SIGN4(gb, signs, 4), *(threadgroup const half4 *)(tg_x + j + 4)));
            acc0 = fma(s, (l < 2) ? db00 : db01, acc0);
        }

        if (has_r1) {
            device const uchar *b1 = w1 + (size_t)b * 82;
            float d1 = float(*(device const half *)b1);
            uchar sc1 = b1[74 + ib32];
            uchar qh1 = b1[66 + ib32];
            float db10 = d1 * (0.5f + float(sc1 & 0xf)) * 0.25f;
            float db11 = d1 * (0.5f + float(sc1 >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                ushort gidx = (ushort)b1[2 + ib32 * 4 + l] | (((ushort)(qh1 >> (2 * l)) & 3) << 8);
                uchar signs = b1[34 + ib32 * 4 + l];
                int j = j0 + l * 8;
                half4 ga = half4(kIQ2SGrid[gidx][0], kIQ2SGrid[gidx][1], kIQ2SGrid[gidx][2], kIQ2SGrid[gidx][3]);
                half4 gb = half4(kIQ2SGrid[gidx][4], kIQ2SGrid[gidx][5], kIQ2SGrid[gidx][6], kIQ2SGrid[gidx][7]);
                float s = float(dot(APPLY_SIGN4(ga, signs, 0), *(threadgroup const half4 *)(tg_x + j))) +
                          float(dot(APPLY_SIGN4(gb, signs, 4), *(threadgroup const half4 *)(tg_x + j + 4)));
                acc1 = fma(s, (l < 2) ? db10 : db11, acc1);
            }
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

kernel void iq1_s_moe_indirect(
    device const GPUExpertDesc *table [[buffer(0)]],
    device const int *ids [[buffer(1)]],
    device const float *x_base [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant GGMLMoeIndParams &p [[buffer(4)]],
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
    float gs = p.is_w2 ? ed.w2_gs : ed.w13_gs;
    device float *out = out_base + (size_t)ei * p.rows;

    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 50;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);

        device const uchar *b0 = w0 + (size_t)b * 50;
        float d0 = float(*(device const half *)b0);
        device const uchar *qhp0 = b0 + 34 + ib32 * 2;
        ushort qh0 = (ushort)qhp0[0] | ((ushort)qhp0[1] << 8);
        float dl0 = d0 * float(2 * ((qh0 >> 12) & 7) + 1);
        half delta0 = (qh0 & 0x8000) ? -0.125h : 0.125h;
        float s0 = 0.0f;
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)b0[2 + ib32 * 4 + l] | (((qh0 >> (3 * l)) & 7) << 8);
            int j = j0 + l * 8;
            half4 ga = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta0;
            half4 gb = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta0;
            s0 += float(dot(ga, *(threadgroup const half4 *)(tg_x + j))) +
                  float(dot(gb, *(threadgroup const half4 *)(tg_x + j + 4)));
        }
        acc0 = fma(s0, dl0, acc0);

        if (has_r1) {
            device const uchar *b1 = w1 + (size_t)b * 50;
            float d1 = float(*(device const half *)b1);
            device const uchar *qhp1 = b1 + 34 + ib32 * 2;
            ushort qh1 = (ushort)qhp1[0] | ((ushort)qhp1[1] << 8);
            float dl1 = d1 * float(2 * ((qh1 >> 12) & 7) + 1);
            half delta1 = (qh1 & 0x8000) ? -0.125h : 0.125h;
            float s1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                ushort gidx = (ushort)b1[2 + ib32 * 4 + l] | (((qh1 >> (3 * l)) & 7) << 8);
                int j = j0 + l * 8;
                half4 ga = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta1;
                half4 gb = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta1;
                s1 += float(dot(ga, *(threadgroup const half4 *)(tg_x + j))) +
                      float(dot(gb, *(threadgroup const half4 *)(tg_x + j + 4)));
            }
            acc1 = fma(s1, dl1, acc1);
        }
    }
    acc0 = simd_sum(acc0) * gs;
    acc1 = simd_sum(acc1) * gs;
    if (lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

// Multi-token GEMV: one expert, up to 8 x vectors. The weight tile is unpacked
// once and dotted with every token. The 32-lane n_sub walk and split_gate_up
// match the single-token kernels.
struct GGMLMultiParams {
    int rows;
    int cols;
    int nb;
    int split_gate_up;
    float gs;
};

kernel void q2_0_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant GGMLMultiParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = p.cols;
    int nb = p.nb < 8 ? p.nb : 8;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 18;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j0 = (b << 6) + (sb << 4);
        device const uchar *blk0 = w0 + (size_t)b * 18;
        float d0 = float(*(device const half *)blk0);
        uchar4 q0 = *(device const uchar4 *)(blk0 + 2 + sb * 4);
        half4 a0 = half4((int)(q0.x & 3) - 1, (int)((q0.x >> 2) & 3) - 1, (int)((q0.x >> 4) & 3) - 1, (int)(q0.x >> 6) - 1);
        half4 b0v = half4((int)(q0.y & 3) - 1, (int)((q0.y >> 2) & 3) - 1, (int)((q0.y >> 4) & 3) - 1, (int)(q0.y >> 6) - 1);
        half4 c0 = half4((int)(q0.z & 3) - 1, (int)((q0.z >> 2) & 3) - 1, (int)((q0.z >> 4) & 3) - 1, (int)(q0.z >> 6) - 1);
        half4 d0v = half4((int)(q0.w & 3) - 1, (int)((q0.w >> 2) & 3) - 1, (int)((q0.w >> 4) & 3) - 1, (int)(q0.w >> 6) - 1);
        float d1 = 0.0f;
        half4 a1 = half4(0.0h), b1v = half4(0.0h), c1 = half4(0.0h), d1v = half4(0.0h);
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 18;
            d1 = float(*(device const half *)blk1);
            uchar4 q1 = *(device const uchar4 *)(blk1 + 2 + sb * 4);
            a1 = half4((int)(q1.x & 3) - 1, (int)((q1.x >> 2) & 3) - 1, (int)((q1.x >> 4) & 3) - 1, (int)(q1.x >> 6) - 1);
            b1v = half4((int)(q1.y & 3) - 1, (int)((q1.y >> 2) & 3) - 1, (int)((q1.y >> 4) & 3) - 1, (int)(q1.y >> 6) - 1);
            c1 = half4((int)(q1.z & 3) - 1, (int)((q1.z >> 2) & 3) - 1, (int)((q1.z >> 4) & 3) - 1, (int)(q1.z >> 6) - 1);
            d1v = half4((int)(q1.w & 3) - 1, (int)((q1.w >> 2) & 3) - 1, (int)((q1.w >> 4) & 3) - 1, (int)(q1.w >> 6) - 1);
        }
        for (int bi = 0; bi < nb; bi++) {
            device const float *x = x_base + (size_t)bi * cols + j0;
            half4 x0 = half4(*(device const float4 *)(x));
            half4 x1 = half4(*(device const float4 *)(x + 4));
            half4 x2 = half4(*(device const float4 *)(x + 8));
            half4 x3 = half4(*(device const float4 *)(x + 12));
            half s0 = dot(a0, x0) + dot(b0v, x1) + dot(c0, x2) + dot(d0v, x3);
            acc0[bi] = fma(float(s0), d0, acc0[bi]);
            if (has_r1) {
                half s1 = dot(a1, x0) + dot(b1v, x1) + dot(c1, x2) + dot(d1v, x3);
                acc1[bi] = fma(float(s1), d1, acc1[bi]);
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * p.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

kernel void ggml_nvfp4_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant GGMLMultiParams &p [[buffer(3)]],
    constant float *fp8_lut [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = p.cols;
    int nb = p.nb < 8 ? p.nb : 8;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 36;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j = (b << 6) + (sb << 4);
        device const uchar *blk0 = w0 + (size_t)b * 36;
        device const uchar *q0 = blk0 + 4 + (sb << 3);
        uchar4 qa0 = *(device const uchar4 *)q0;
        uchar4 qb0 = *(device const uchar4 *)(q0 + 4);
        half4 w0lo0 = half4(kE2M1_H[qa0.x & 15], kE2M1_H[qa0.y & 15], kE2M1_H[qa0.z & 15], kE2M1_H[qa0.w & 15]);
        half4 w0lo1 = half4(kE2M1_H[qb0.x & 15], kE2M1_H[qb0.y & 15], kE2M1_H[qb0.z & 15], kE2M1_H[qb0.w & 15]);
        half4 w0hi0 = half4(kE2M1_H[qa0.x >> 4], kE2M1_H[qa0.y >> 4], kE2M1_H[qa0.z >> 4], kE2M1_H[qa0.w >> 4]);
        half4 w0hi1 = half4(kE2M1_H[qb0.x >> 4], kE2M1_H[qb0.y >> 4], kE2M1_H[qb0.z >> 4], kE2M1_H[qb0.w >> 4]);
        float sc0 = fp8_lut[blk0[sb]];
        float sc1 = 0.0f;
        half4 w1lo0 = half4(0.0h), w1lo1 = half4(0.0h), w1hi0 = half4(0.0h), w1hi1 = half4(0.0h);
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 36;
            device const uchar *q1 = blk1 + 4 + (sb << 3);
            uchar4 qa1 = *(device const uchar4 *)q1;
            uchar4 qb1 = *(device const uchar4 *)(q1 + 4);
            w1lo0 = half4(kE2M1_H[qa1.x & 15], kE2M1_H[qa1.y & 15], kE2M1_H[qa1.z & 15], kE2M1_H[qa1.w & 15]);
            w1lo1 = half4(kE2M1_H[qb1.x & 15], kE2M1_H[qb1.y & 15], kE2M1_H[qb1.z & 15], kE2M1_H[qb1.w & 15]);
            w1hi0 = half4(kE2M1_H[qa1.x >> 4], kE2M1_H[qa1.y >> 4], kE2M1_H[qa1.z >> 4], kE2M1_H[qa1.w >> 4]);
            w1hi1 = half4(kE2M1_H[qb1.x >> 4], kE2M1_H[qb1.y >> 4], kE2M1_H[qb1.z >> 4], kE2M1_H[qb1.w >> 4]);
            sc1 = fp8_lut[blk1[sb]];
        }
        for (int bi = 0; bi < nb; bi++) {
            device const float *x = x_base + (size_t)bi * cols + j;
            half4 x0 = half4(*(device const float4 *)(x));
            half4 x1 = half4(*(device const float4 *)(x + 4));
            half4 x2 = half4(*(device const float4 *)(x + 8));
            half4 x3 = half4(*(device const float4 *)(x + 12));
            half4 dlo = w0lo0 * x0;
            dlo = fma(w0lo1, x1, dlo);
            half4 dhi = w0hi0 * x2;
            dhi = fma(w0hi1, x3, dhi);
            half4 ds = dlo + dhi;
            acc0[bi] = fma(float(ds.x + ds.y) + float(ds.z + ds.w), sc0, acc0[bi]);
            if (has_r1) {
                half4 dlo1 = w1lo0 * x0;
                dlo1 = fma(w1lo1, x1, dlo1);
                half4 dhi1 = w1hi0 * x2;
                dhi1 = fma(w1hi1, x3, dhi1);
                half4 ds1 = dlo1 + dhi1;
                acc1[bi] = fma(float(ds1.x + ds1.y) + float(ds1.z + ds1.w), sc1, acc1[bi]);
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * p.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

kernel void iq2_xxs_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant GGMLMultiParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = p.cols;
    int nb = p.nb < 8 ? p.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 66;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk0 = w0 + (size_t)b * 66;
        float d0 = float(*(device const half *)blk0);
        device const uchar *q20 = blk0 + 2 + ib32 * 8;
        uint aux0 = (uint)q20[4] | ((uint)q20[5] << 8) | ((uint)q20[6] << 16) | ((uint)q20[7] << 24);
        float db0 = d0 * (0.5f + float(aux0 >> 28)) * 0.25f;
        half4 ga0[4], gb0[4];
        uchar sg0[4];
        for (int l = 0; l < 4; l++) {
            uchar gidx = q20[l];
            sg0[l] = kSignsIQ2XS[(aux0 >> (7 * l)) & 127];
            ga0[l] = half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]);
            gb0[l] = half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]);
        }
        float db1 = 0.0f;
        half4 ga1[4], gb1[4];
        uchar sg1[4];
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 66;
            float d1 = float(*(device const half *)blk1);
            device const uchar *q21 = blk1 + 2 + ib32 * 8;
            uint aux1 = (uint)q21[4] | ((uint)q21[5] << 8) | ((uint)q21[6] << 16) | ((uint)q21[7] << 24);
            db1 = d1 * (0.5f + float(aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uchar gidx = q21[l];
                sg1[l] = kSignsIQ2XS[(aux1 >> (7 * l)) & 127];
                ga1[l] = half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]);
                gb1[l] = half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]);
            }
        }
        for (int bi = 0; bi < nb; bi++) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                int j = j0 + l * 8;
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                s0 += float(dot(APPLY_SIGN4(ga0[l], sg0[l], 0), x0)) + float(dot(APPLY_SIGN4(gb0[l], sg0[l], 4), x1));
                if (has_r1) {
                    s1 += float(dot(APPLY_SIGN4(ga1[l], sg1[l], 0), x0)) + float(dot(APPLY_SIGN4(gb1[l], sg1[l], 4), x1));
                }
            }
            acc0[bi] = fma(s0, db0, acc0[bi]);
            if (has_r1) acc1[bi] = fma(s1, db1, acc1[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * p.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

struct MultiIDDesc {
    ulong raw;
    ulong x;
    ulong out;
    int nb;
    int rows;
    int cols;
    int split;
    float gs;
    int pad0;
};

kernel void iq2_xxs_mat_multi_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int r0 = (int)(tg_pos.x * 8 + sg_id * 2);
    if (r0 >= d.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < d.rows);
    int half_rows = d.rows >> 1;
    int sr0 = d.split ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = d.split ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 66;
    device const uchar *raw = (device const uchar *)d.raw;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk0 = w0 + (size_t)b * 66;
        float d0 = float(*(device const half *)blk0);
        device const uchar *q20 = blk0 + 2 + ib32 * 8;
        uint aux0 = (uint)q20[4] | ((uint)q20[5] << 8) | ((uint)q20[6] << 16) | ((uint)q20[7] << 24);
        float db0 = d0 * (0.5f + float(aux0 >> 28)) * 0.25f;
        half4 ga0[4], gb0[4];
        uchar sg0[4];
        for (int l = 0; l < 4; l++) {
            uchar gidx = q20[l];
            sg0[l] = kSignsIQ2XS[(aux0 >> (7 * l)) & 127];
            ga0[l] = half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]);
            gb0[l] = half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]);
        }
        float db1 = 0.0f;
        half4 ga1[4], gb1[4];
        uchar sg1[4];
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 66;
            float d1 = float(*(device const half *)blk1);
            device const uchar *q21 = blk1 + 2 + ib32 * 8;
            uint aux1 = (uint)q21[4] | ((uint)q21[5] << 8) | ((uint)q21[6] << 16) | ((uint)q21[7] << 24);
            db1 = d1 * (0.5f + float(aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uchar gidx = q21[l];
                sg1[l] = kSignsIQ2XS[(aux1 >> (7 * l)) & 127];
                ga1[l] = half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]);
                gb1[l] = half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]);
            }
        }
        for (int bi = 0; bi < nb; bi++) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                int j = j0 + l * 8;
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                s0 += float(dot(APPLY_SIGN4(ga0[l], sg0[l], 0), x0)) + float(dot(APPLY_SIGN4(gb0[l], sg0[l], 4), x1));
                if (has_r1) {
                    s1 += float(dot(APPLY_SIGN4(ga1[l], sg1[l], 0), x0)) + float(dot(APPLY_SIGN4(gb1[l], sg1[l], 4), x1));
                }
            }
            acc0[bi] = fma(s0, db0, acc0[bi]);
            if (has_r1) acc1[bi] = fma(s1, db1, acc1[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * d.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * d.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * d.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * d.rows + r1] = v1;
        }
    }
}

kernel void iq1_s_row_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row = (int)(tg_pos.x * 128 + sg_id * 32 + lane);
    if (row >= d.rows) return;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int half_rows = d.rows >> 1;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 50;
    device const uchar *w = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < n_blocks; b++) {
        device const uchar *blk = w + (size_t)b * 50;
        float scale = float(*(device const half *)blk);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            int j0 = (b << 8) + (ib32 << 5);
            device const uchar *qhp = blk + 34 + ib32 * 2;
            ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
            float dl = scale * float(2 * ((qh >> 12) & 7) + 1);
            half delta = (qh & 0x8000) ? -0.125h : 0.125h;
            float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int l = 0; l < 4; l++) {
                ushort gidx = (ushort)blk[2 + ib32 * 4 + l] | (((qh >> (3 * l)) & 7) << 8);
                half4 ga = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta;
                half4 gb = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta;
                int j = j0 + l * 8;
                for (int bi = 0; bi < nb; bi++) {
                    device const float *x = x_base + (size_t)bi * cols + j;
                    half4 x0 = half4(*(device const float4 *)(x));
                    half4 x1 = half4(*(device const float4 *)(x + 4));
                    s[bi] += float(dot(ga, x0)) + float(dot(gb, x1));
                }
            }
            for (int bi = 0; bi < nb; bi++) acc[bi] = fma(s[bi], dl, acc[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) out_base[(size_t)bi * d.rows + row] = acc[bi] * d.gs;
}

kernel void q2_0_row_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row = (int)(tg_pos.x * 128 + sg_id * 32 + lane);
    if (row >= d.rows) return;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int half_rows = d.rows >> 1;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    int n_blocks = cols >> 6;
    size_t row_bytes = (size_t)n_blocks * 18;
    device const uchar *w = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < n_blocks; b++) {
        device const uchar *blk = w + (size_t)b * 18;
        float scale = float(*(device const half *)blk);
        for (int sb = 0; sb < 4; sb++) {
            int j0 = (b << 6) + (sb << 4);
            uchar4 q = *(device const uchar4 *)(blk + 2 + sb * 4);
            half4 a = half4((int)(q.x & 3) - 1, (int)((q.x >> 2) & 3) - 1, (int)((q.x >> 4) & 3) - 1, (int)(q.x >> 6) - 1);
            half4 bv = half4((int)(q.y & 3) - 1, (int)((q.y >> 2) & 3) - 1, (int)((q.y >> 4) & 3) - 1, (int)(q.y >> 6) - 1);
            half4 c = half4((int)(q.z & 3) - 1, (int)((q.z >> 2) & 3) - 1, (int)((q.z >> 4) & 3) - 1, (int)(q.z >> 6) - 1);
            half4 dv = half4((int)(q.w & 3) - 1, (int)((q.w >> 2) & 3) - 1, (int)((q.w >> 4) & 3) - 1, (int)(q.w >> 6) - 1);
            for (int bi = 0; bi < nb; bi++) {
                device const float *x = x_base + (size_t)bi * cols + j0;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                half4 x2 = half4(*(device const float4 *)(x + 8));
                half4 x3 = half4(*(device const float4 *)(x + 12));
                half s = dot(a, x0) + dot(bv, x1) + dot(c, x2) + dot(dv, x3);
                acc[bi] = fma(float(s), scale, acc[bi]);
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) out_base[(size_t)bi * d.rows + row] = acc[bi] * d.gs;
}

kernel void iq1_s_l4_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int sub = (int)lane & 3;
    int row = (int)(tg_pos.x * 32 + sg_id * 8 + (lane >> 2));
    if (row >= d.rows) return;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int half_rows = d.rows >> 1;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 50;
    device const uchar *blk_row = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = sub; idx < n_sub; idx += 4) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk = blk_row + (size_t)b * 50;
        float scale = float(*(device const half *)blk);
        device const uchar *qhp = blk + 34 + ib32 * 2;
        ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
        float dl = scale * float(2 * ((qh >> 12) & 7) + 1);
        half delta = (qh & 0x8000) ? -0.125h : 0.125h;
        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)blk[2 + ib32 * 4 + l] | (((qh >> (3 * l)) & 7) << 8);
            half4 ga = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta;
            half4 gb = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta;
            int j = j0 + l * 8;
            for (int bi = 0; bi < nb; bi++) {
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                s[bi] += float(dot(ga, x0)) + float(dot(gb, x1));
            }
        }
        for (int bi = 0; bi < nb; bi++) acc[bi] = fma(s[bi], dl, acc[bi]);
    }
    for (int bi = 0; bi < nb; bi++) {
        float v = acc[bi];
        v += simd_shuffle_xor(v, 1u);
        v += simd_shuffle_xor(v, 2u);
        if (sub == 0) out_base[(size_t)bi * d.rows + row] = v * d.gs;
    }
}

kernel void q2_0_l4_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int sub = (int)lane & 3;
    int row = (int)(tg_pos.x * 32 + sg_id * 8 + (lane >> 2));
    if (row >= d.rows) return;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int half_rows = d.rows >> 1;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 18;
    device const uchar *blk_row = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = sub; idx < n_sub; idx += 4) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j0 = (b << 6) + (sb << 4);
        device const uchar *blk = blk_row + (size_t)b * 18;
        float scale = float(*(device const half *)blk);
        uchar4 q = *(device const uchar4 *)(blk + 2 + sb * 4);
        half4 a = half4((int)(q.x & 3) - 1, (int)((q.x >> 2) & 3) - 1, (int)((q.x >> 4) & 3) - 1, (int)(q.x >> 6) - 1);
        half4 bv = half4((int)(q.y & 3) - 1, (int)((q.y >> 2) & 3) - 1, (int)((q.y >> 4) & 3) - 1, (int)(q.y >> 6) - 1);
        half4 c = half4((int)(q.z & 3) - 1, (int)((q.z >> 2) & 3) - 1, (int)((q.z >> 4) & 3) - 1, (int)(q.z >> 6) - 1);
        half4 dv = half4((int)(q.w & 3) - 1, (int)((q.w >> 2) & 3) - 1, (int)((q.w >> 4) & 3) - 1, (int)(q.w >> 6) - 1);
        for (int bi = 0; bi < nb; bi++) {
            device const float *x = x_base + (size_t)bi * cols + j0;
            half4 x0 = half4(*(device const float4 *)(x));
            half4 x1 = half4(*(device const float4 *)(x + 4));
            half4 x2 = half4(*(device const float4 *)(x + 8));
            half4 x3 = half4(*(device const float4 *)(x + 12));
            half s = dot(a, x0) + dot(bv, x1) + dot(c, x2) + dot(dv, x3);
            acc[bi] = fma(float(s), scale, acc[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v = acc[bi];
        v += simd_shuffle_xor(v, 1u);
        v += simd_shuffle_xor(v, 2u);
        if (sub == 0) out_base[(size_t)bi * d.rows + row] = v * d.gs;
    }
}

kernel void iq1_s_mat_multi_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int r0 = (int)(tg_pos.x * 8 + sg_id * 2);
    if (r0 >= d.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < d.rows);
    int half_rows = d.rows >> 1;
    int sr0 = d.split ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = d.split ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 50;
    device const uchar *raw = (device const uchar *)d.raw;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk0 = w0 + (size_t)b * 50;
        float d0 = float(*(device const half *)blk0);
        device const uchar *qhp0 = blk0 + 34 + ib32 * 2;
        ushort qh0 = (ushort)qhp0[0] | ((ushort)qhp0[1] << 8);
        float dl0 = d0 * float(2 * ((qh0 >> 12) & 7) + 1);
        half delta0 = (qh0 & 0x8000) ? -0.125h : 0.125h;
        half4 ga0[4], gb0[4];
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)blk0[2 + ib32 * 4 + l] | (((qh0 >> (3 * l)) & 7) << 8);
            ga0[l] = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta0;
            gb0[l] = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta0;
        }
        float dl1 = 0.0f;
        half4 ga1[4], gb1[4];
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 50;
            float d1 = float(*(device const half *)blk1);
            device const uchar *qhp1 = blk1 + 34 + ib32 * 2;
            ushort qh1 = (ushort)qhp1[0] | ((ushort)qhp1[1] << 8);
            dl1 = d1 * float(2 * ((qh1 >> 12) & 7) + 1);
            half delta1 = (qh1 & 0x8000) ? -0.125h : 0.125h;
            for (int l = 0; l < 4; l++) {
                ushort gidx = (ushort)blk1[2 + ib32 * 4 + l] | (((qh1 >> (3 * l)) & 7) << 8);
                ga1[l] = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta1;
                gb1[l] = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta1;
            }
        }
        for (int bi = 0; bi < nb; bi++) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                int j = j0 + l * 8;
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                s0 += float(dot(ga0[l], x0)) + float(dot(gb0[l], x1));
                if (has_r1) s1 += float(dot(ga1[l], x0)) + float(dot(gb1[l], x1));
            }
            acc0[bi] = fma(s0, dl0, acc0[bi]);
            if (has_r1) acc1[bi] = fma(s1, dl1, acc1[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * d.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * d.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * d.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * d.rows + r1] = v1;
        }
    }
}

kernel void q2_0_mat_multi_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int r0 = (int)(tg_pos.x * 8 + sg_id * 2);
    if (r0 >= d.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < d.rows);
    int half_rows = d.rows >> 1;
    int sr0 = d.split ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = d.split ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 18;
    device const uchar *raw = (device const uchar *)d.raw;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;
    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j0 = (b << 6) + (sb << 4);
        device const uchar *blk0 = w0 + (size_t)b * 18;
        float d0 = float(*(device const half *)blk0);
        uchar4 q0 = *(device const uchar4 *)(blk0 + 2 + sb * 4);
        half4 a0 = half4((int)(q0.x & 3) - 1, (int)((q0.x >> 2) & 3) - 1, (int)((q0.x >> 4) & 3) - 1, (int)(q0.x >> 6) - 1);
        half4 b0v = half4((int)(q0.y & 3) - 1, (int)((q0.y >> 2) & 3) - 1, (int)((q0.y >> 4) & 3) - 1, (int)(q0.y >> 6) - 1);
        half4 c0 = half4((int)(q0.z & 3) - 1, (int)((q0.z >> 2) & 3) - 1, (int)((q0.z >> 4) & 3) - 1, (int)(q0.z >> 6) - 1);
        half4 d0v = half4((int)(q0.w & 3) - 1, (int)((q0.w >> 2) & 3) - 1, (int)((q0.w >> 4) & 3) - 1, (int)(q0.w >> 6) - 1);
        float d1 = 0.0f;
        half4 a1 = half4(0.0h), b1v = half4(0.0h), c1 = half4(0.0h), d1v = half4(0.0h);
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 18;
            d1 = float(*(device const half *)blk1);
            uchar4 q1 = *(device const uchar4 *)(blk1 + 2 + sb * 4);
            a1 = half4((int)(q1.x & 3) - 1, (int)((q1.x >> 2) & 3) - 1, (int)((q1.x >> 4) & 3) - 1, (int)(q1.x >> 6) - 1);
            b1v = half4((int)(q1.y & 3) - 1, (int)((q1.y >> 2) & 3) - 1, (int)((q1.y >> 4) & 3) - 1, (int)(q1.y >> 6) - 1);
            c1 = half4((int)(q1.z & 3) - 1, (int)((q1.z >> 2) & 3) - 1, (int)((q1.z >> 4) & 3) - 1, (int)(q1.z >> 6) - 1);
            d1v = half4((int)(q1.w & 3) - 1, (int)((q1.w >> 2) & 3) - 1, (int)((q1.w >> 4) & 3) - 1, (int)(q1.w >> 6) - 1);
        }
        for (int bi = 0; bi < nb; bi++) {
            device const float *x = x_base + (size_t)bi * cols + j0;
            half4 x0 = half4(*(device const float4 *)(x));
            half4 x1 = half4(*(device const float4 *)(x + 4));
            half4 x2 = half4(*(device const float4 *)(x + 8));
            half4 x3 = half4(*(device const float4 *)(x + 12));
            half s0 = dot(a0, x0) + dot(b0v, x1) + dot(c0, x2) + dot(d0v, x3);
            acc0[bi] = fma(float(s0), d0, acc0[bi]);
            if (has_r1) {
                half s1 = dot(a1, x0) + dot(b1v, x1) + dot(c1, x2) + dot(d1v, x3);
                acc1[bi] = fma(float(s1), d1, acc1[bi]);
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * d.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * d.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * d.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * d.rows + r1] = v1;
        }
    }
}

kernel void iq1_s_mm8_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if (row_base >= d.rows) return;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 50;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row = row_base + row_local;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    device const uchar *raw = (device const uchar *)d.raw;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    device const uchar *wrow = raw + (size_t)sr * row_bytes;

    threadgroup half smem[4][8 * 32 + 64];
    threadgroup half *wtile = smem[sg_id];
    threadgroup half *xtile = wtile + 8 * 32;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (int k0 = 0; k0 < cols; k0 += 32) {
        int b = k0 >> 8;
        int ib32 = (k0 >> 5) & 7;
        device const uchar *blk = wrow + (size_t)b * 50;
        device const uchar *qhp = blk + 34 + ib32 * 2;
        ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
        float dl = float(*(device const half *)blk) * float(2 * ((qh >> 12) & 7) + 1);
        half delta = (qh & 0x8000) ? -0.125h : 0.125h;
        ushort gidx = (ushort)blk[2 + ib32 * 4 + lpack] | (((qh >> (3 * lpack)) & 7) << 8);
        half4 ga = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta;
        half4 gb = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta;
        half sh = half(dl);
        threadgroup half *dstw = wtile + row_local * 32 + lpack * 8;
        dstw[0] = ga.x * sh; dstw[1] = ga.y * sh; dstw[2] = ga.z * sh; dstw[3] = ga.w * sh;
        dstw[4] = gb.x * sh; dstw[5] = gb.y * sh; dstw[6] = gb.z * sh; dstw[7] = gb.w * sh;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int ki = 0; ki < 4; ki++) {
            int kk = k0 + ki * 8;
            for (int e = (int)lane; e < 64; e += 32) {
                int k = e >> 3;
                int bi = e & 7;
                float xv = (bi < nb) ? x_base[(size_t)bi * cols + kk + k] : 0.0f;
                xtile[k * 8 + bi] = half(xv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 ma;
            simdgroup_half8x8 mb;
            simdgroup_load(ma, wtile + ki * 8, 32, 0, false);
            simdgroup_load(mb, xtile, 8, 0, false);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float cs[4][64];
    simdgroup_store(acc, cs[sg_id], 8, 0, false);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8 && row_base + (int)lane < d.rows) {
        int orow = row_base + (int)lane;
        for (int bi = 0; bi < nb; bi++) {
            out_base[(size_t)bi * d.rows + orow] = cs[sg_id][(int)lane * 8 + bi] * d.gs;
        }
    }
}

kernel void iq1_s_mm32_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if ((int)(tg_pos.x * 32) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 50;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < d.rows;
    int safe_row = valid ? row : (d.rows - 1);
    int sr = d.split ? ((safe_row & 1) ? (half_rows + (safe_row >> 1)) : (safe_row >> 1)) : safe_row;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;

    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        if (valid) {
            int b = k0 >> 8;
            int ib32 = (k0 >> 5) & 7;
            device const uchar *blk = wrow + (size_t)b * 50;
            device const uchar *qhp = blk + 34 + ib32 * 2;
            ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
            half sh = half(float(*(device const half *)blk) * float(2 * ((qh >> 12) & 7) + 1));
            half delta = (qh & 0x8000) ? -0.125h : 0.125h;
            ushort gidx = (ushort)blk[2 + ib32 * 4 + lpack] | (((qh >> (3 * lpack)) & 7) << 8);
            half4 ga = (half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta) * sh;
            half4 gb = (half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta) * sh;
            threadgroup half *dstw = &wtile[sg_id * 8 + row_local][lpack * 8];
            dstw[0] = ga.x; dstw[1] = ga.y; dstw[2] = ga.z; dstw[3] = ga.w;
            dstw[4] = gb.x; dstw[5] = gb.y; dstw[6] = gb.z; dstw[7] = gb.w;
        } else {
            threadgroup half *dstw = &wtile[sg_id * 8 + row_local][lpack * 8];
            for (int j = 0; j < 8; j++) dstw[j] = 0.0h;
        }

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
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &wtile[sg_id * 8][ki * 8], 32, 0, false);
            simdgroup_load(mb, &xtile[ki * 8][0], 32, 0, false);
            simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
            if (npanels > 1) {
                simdgroup_load(mb, &xtile[ki * 8][8], 32, 0, false);
                simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            }
            if (npanels > 2) {
                simdgroup_load(mb, &xtile[ki * 8][16], 32, 0, false);
                simdgroup_multiply_accumulate(acc2, ma, mb, acc2);
            }
            if (npanels > 3) {
                simdgroup_load(mb, &xtile[ki * 8][24], 32, 0, false);
                simdgroup_multiply_accumulate(acc3, ma, mb, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base < d.rows) {
        simdgroup_store(acc0, cs[sg_id][0], 8, 0, false);
        if (npanels > 1) simdgroup_store(acc1, cs[sg_id][1], 8, 0, false);
        if (npanels > 2) simdgroup_store(acc2, cs[sg_id][2], 8, 0, false);
        if (npanels > 3) simdgroup_store(acc3, cs[sg_id][3], 8, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8 && row_base + (int)lane < d.rows) {
            int orow = row_base + (int)lane;
            float gs = d.gs;
            for (int bi = 0; bi < nb; bi++) {
                out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * gs;
            }
        }
    }
}
kernel void q2_0_mm32_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if ((int)(tg_pos.x * 32) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 6;
    size_t row_bytes = (size_t)n_blocks * 18;
    int row_local = (int)lane & 7;
    int sub = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < d.rows;
    int safe_row = valid ? row : (d.rows - 1);
    int sr = d.split ? ((safe_row & 1) ? (half_rows + (safe_row >> 1)) : (safe_row >> 1)) : safe_row;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;

    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        if (valid) {
            int b = k0 >> 6;
            int hblk = (k0 >> 5) & 1;
            device const uchar *blk = wrow + (size_t)b * 18;
            half sh = *(device const half *)blk;
            device const uchar *qp = blk + 2 + hblk * 8 + sub * 2;
            uchar q0 = qp[0];
            uchar q1 = qp[1];
            threadgroup half *dstw = &wtile[sg_id * 8 + row_local][sub * 8];
            dstw[0] = half((int)(q0 & 3) - 1) * sh;
            dstw[1] = half((int)((q0 >> 2) & 3) - 1) * sh;
            dstw[2] = half((int)((q0 >> 4) & 3) - 1) * sh;
            dstw[3] = half((int)(q0 >> 6) - 1) * sh;
            dstw[4] = half((int)(q1 & 3) - 1) * sh;
            dstw[5] = half((int)((q1 >> 2) & 3) - 1) * sh;
            dstw[6] = half((int)((q1 >> 4) & 3) - 1) * sh;
            dstw[7] = half((int)(q1 >> 6) - 1) * sh;
        } else {
            threadgroup half *dstw = &wtile[sg_id * 8 + row_local][sub * 8];
            for (int j = 0; j < 8; j++) dstw[j] = 0.0h;
        }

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
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &wtile[sg_id * 8][ki * 8], 32, 0, false);
            simdgroup_load(mb, &xtile[ki * 8][0], 32, 0, false);
            simdgroup_multiply_accumulate(acc0, ma, mb, acc0);
            if (npanels > 1) {
                simdgroup_load(mb, &xtile[ki * 8][8], 32, 0, false);
                simdgroup_multiply_accumulate(acc1, ma, mb, acc1);
            }
            if (npanels > 2) {
                simdgroup_load(mb, &xtile[ki * 8][16], 32, 0, false);
                simdgroup_multiply_accumulate(acc2, ma, mb, acc2);
            }
            if (npanels > 3) {
                simdgroup_load(mb, &xtile[ki * 8][24], 32, 0, false);
                simdgroup_multiply_accumulate(acc3, ma, mb, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base < d.rows) {
        simdgroup_store(acc0, cs[sg_id][0], 8, 0, false);
        if (npanels > 1) simdgroup_store(acc1, cs[sg_id][1], 8, 0, false);
        if (npanels > 2) simdgroup_store(acc2, cs[sg_id][2], 8, 0, false);
        if (npanels > 3) simdgroup_store(acc3, cs[sg_id][3], 8, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8 && row_base + (int)lane < d.rows) {
            int orow = row_base + (int)lane;
            float gs = d.gs;
            for (int bi = 0; bi < nb; bi++) {
                out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * gs;
            }
        }
    }
}

#define MM32_LOAD_X_AND_MMA() do { \
    int xk = x_sub * 8; \
    float4 xv0 = x_valid ? *(device const float4 *)(x_tok + k0 + xk) : float4(0.0f); \
    float4 xv1 = x_valid ? *(device const float4 *)(x_tok + k0 + xk + 4) : float4(0.0f); \
    xtile[xk + 0][x_bi] = half(xv0.x); \
    xtile[xk + 1][x_bi] = half(xv0.y); \
    xtile[xk + 2][x_bi] = half(xv0.z); \
    xtile[xk + 3][x_bi] = half(xv0.w); \
    xtile[xk + 4][x_bi] = half(xv1.x); \
    xtile[xk + 5][x_bi] = half(xv1.y); \
    xtile[xk + 6][x_bi] = half(xv1.z); \
    xtile[xk + 7][x_bi] = half(xv1.w); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (int ki = 0; ki < 4; ki++) { \
        simdgroup_half8x8 ma, mb; \
        simdgroup_load(ma, &wtile[sg_id * 8][ki * 8], 32, 0, false); \
        simdgroup_load(mb, &xtile[ki * 8][0], 32, 0, false); \
        simdgroup_multiply_accumulate(acc0, ma, mb, acc0); \
        if (npanels > 1) { \
            simdgroup_load(mb, &xtile[ki * 8][8], 32, 0, false); \
            simdgroup_multiply_accumulate(acc1, ma, mb, acc1); \
        } \
        if (npanels > 2) { \
            simdgroup_load(mb, &xtile[ki * 8][16], 32, 0, false); \
            simdgroup_multiply_accumulate(acc2, ma, mb, acc2); \
        } \
        if (npanels > 3) { \
            simdgroup_load(mb, &xtile[ki * 8][24], 32, 0, false); \
            simdgroup_multiply_accumulate(acc3, ma, mb, acc3); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
} while (0)

#define MM32_STORE_OUT() do { \
    if (row_base < d.rows) { \
        simdgroup_store(acc0, cs[sg_id][0], 8, 0, false); \
        if (npanels > 1) simdgroup_store(acc1, cs[sg_id][1], 8, 0, false); \
        if (npanels > 2) simdgroup_store(acc2, cs[sg_id][2], 8, 0, false); \
        if (npanels > 3) simdgroup_store(acc3, cs[sg_id][3], 8, 0, false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (lane < 8 && row_base + (int)lane < d.rows) { \
            int orow = row_base + (int)lane; \
            float gs = d.gs; \
            for (int bi = 0; bi < nb; bi++) { \
                out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * gs; \
            } \
        } \
    } \
} while (0)

kernel void iq2_xxs_mm32_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if ((int)(tg_pos.x * 32) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 66;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < d.rows;
    int safe_row = valid ? row : (d.rows - 1);
    int sr = d.split ? ((safe_row & 1) ? (half_rows + (safe_row >> 1)) : (safe_row >> 1)) : safe_row;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        threadgroup half *dstw = &wtile[sg_id * 8 + row_local][lpack * 8];
        if (valid) {
            int b = k0 >> 8;
            int ib32 = (k0 >> 5) & 7;
            device const uchar *blk = wrow + (size_t)b * 66;
            device const uchar *q2 = blk + 2 + ib32 * 8;
            uint aux = (uint)q2[4] | ((uint)q2[5] << 8) | ((uint)q2[6] << 16) | ((uint)q2[7] << 24);
            half db = half(float(*(device const half *)blk) * (0.5f + float(aux >> 28)) * 0.25f);
            uchar gidx = q2[lpack];
            uchar sg = kSignsIQ2XS[(aux >> (7 * lpack)) & 127];
            half4 ga = APPLY_SIGN4(half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]), sg, 0) * db;
            half4 gb = APPLY_SIGN4(half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]), sg, 4) * db;
            dstw[0] = ga.x; dstw[1] = ga.y; dstw[2] = ga.z; dstw[3] = ga.w;
            dstw[4] = gb.x; dstw[5] = gb.y; dstw[6] = gb.z; dstw[7] = gb.w;
        } else {
            for (int j = 0; j < 8; j++) dstw[j] = 0.0h;
        }
        MM32_LOAD_X_AND_MMA();
    }
    MM32_STORE_OUT();
}

#define MM64_LOAD_X_AND_MMA() do { \
    int xk = x_sub * 8; \
    float4 xv0 = x_valid ? *(device const float4 *)(x_tok + k0 + xk) : float4(0.0f); \
    float4 xv1 = x_valid ? *(device const float4 *)(x_tok + k0 + xk + 4) : float4(0.0f); \
    xtile[xk + 0][x_bi] = half(xv0.x); \
    xtile[xk + 1][x_bi] = half(xv0.y); \
    xtile[xk + 2][x_bi] = half(xv0.z); \
    xtile[xk + 3][x_bi] = half(xv0.w); \
    xtile[xk + 4][x_bi] = half(xv1.x); \
    xtile[xk + 5][x_bi] = half(xv1.y); \
    xtile[xk + 6][x_bi] = half(xv1.z); \
    xtile[xk + 7][x_bi] = half(xv1.w); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (int ki = 0; ki < 4; ki++) { \
        simdgroup_half8x8 ma0, ma1, mb; \
        simdgroup_load(ma0, &wtile[sg_id * 16][ki * 8], 32, 0, false); \
        simdgroup_load(ma1, &wtile[sg_id * 16 + 8][ki * 8], 32, 0, false); \
        simdgroup_load(mb, &xtile[ki * 8][0], 32, 0, false); \
        simdgroup_multiply_accumulate(a00, ma0, mb, a00); \
        simdgroup_multiply_accumulate(a10, ma1, mb, a10); \
        if (npanels > 1) { \
            simdgroup_load(mb, &xtile[ki * 8][8], 32, 0, false); \
            simdgroup_multiply_accumulate(a01, ma0, mb, a01); \
            simdgroup_multiply_accumulate(a11, ma1, mb, a11); \
        } \
        if (npanels > 2) { \
            simdgroup_load(mb, &xtile[ki * 8][16], 32, 0, false); \
            simdgroup_multiply_accumulate(a02, ma0, mb, a02); \
            simdgroup_multiply_accumulate(a12, ma1, mb, a12); \
        } \
        if (npanels > 3) { \
            simdgroup_load(mb, &xtile[ki * 8][24], 32, 0, false); \
            simdgroup_multiply_accumulate(a03, ma0, mb, a03); \
            simdgroup_multiply_accumulate(a13, ma1, mb, a13); \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
} while (0)

#define MM64_STORE_OUT() do { \
    if (row_base < d.rows) { \
        simdgroup_store(a00, cs[sg_id][0], 8, 0, false); \
        if (npanels > 1) simdgroup_store(a01, cs[sg_id][1], 8, 0, false); \
        if (npanels > 2) simdgroup_store(a02, cs[sg_id][2], 8, 0, false); \
        if (npanels > 3) simdgroup_store(a03, cs[sg_id][3], 8, 0, false); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (lane < 8 && row_base + (int)lane < d.rows) { \
            int orow = row_base + (int)lane; \
            for (int bi = 0; bi < nb; bi++) { \
                out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * d.gs; \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (row_base + 8 < d.rows) { \
            simdgroup_store(a10, cs[sg_id][0], 8, 0, false); \
            if (npanels > 1) simdgroup_store(a11, cs[sg_id][1], 8, 0, false); \
            if (npanels > 2) simdgroup_store(a12, cs[sg_id][2], 8, 0, false); \
            if (npanels > 3) simdgroup_store(a13, cs[sg_id][3], 8, 0, false); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            if (lane < 8 && row_base + 8 + (int)lane < d.rows) { \
                int orow = row_base + 8 + (int)lane; \
                for (int bi = 0; bi < nb; bi++) { \
                    out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * d.gs; \
                } \
            } \
        } \
    } \
} while (0)

kernel void iq1_s_mm64_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 64 + sg_id * 16);
    if ((int)(tg_pos.x * 64) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 50;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row0 = row_base + row_local;
    int row1 = row_base + 8 + row_local;
    bool valid0 = row0 < d.rows;
    bool valid1 = row1 < d.rows;
    int safe0 = valid0 ? row0 : (d.rows - 1);
    int safe1 = valid1 ? row1 : (d.rows - 1);
    int sr0 = d.split ? ((safe0 & 1) ? (half_rows + (safe0 >> 1)) : (safe0 >> 1)) : safe0;
    int sr1 = d.split ? ((safe1 & 1) ? (half_rows + (safe1 >> 1)) : (safe1 >> 1)) : safe1;
    device const uchar *wrow0 = (device const uchar *)d.raw + (size_t)sr0 * row_bytes;
    device const uchar *wrow1 = (device const uchar *)d.raw + (size_t)sr1 * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[64][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        int b = k0 >> 8;
        int ib32 = (k0 >> 5) & 7;
        threadgroup half *dstw0 = &wtile[sg_id * 16 + row_local][lpack * 8];
        if (valid0) {
            device const uchar *blk = wrow0 + (size_t)b * 50;
            device const uchar *qhp = blk + 34 + ib32 * 2;
            ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
            half sh = half(float(*(device const half *)blk) * float(2 * ((qh >> 12) & 7) + 1));
            half delta = (qh & 0x8000) ? -0.125h : 0.125h;
            ushort gidx = (ushort)blk[2 + ib32 * 4 + lpack] | (((qh >> (3 * lpack)) & 7) << 8);
            *(threadgroup half4 *)(dstw0) = (half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta) * sh;
            *(threadgroup half4 *)(dstw0 + 4) = (half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta) * sh;
        } else {
            *(threadgroup half4 *)(dstw0) = half4(0.0h);
            *(threadgroup half4 *)(dstw0 + 4) = half4(0.0h);
        }
        threadgroup half *dstw1 = &wtile[sg_id * 16 + 8 + row_local][lpack * 8];
        if (valid1) {
            device const uchar *blk = wrow1 + (size_t)b * 50;
            device const uchar *qhp = blk + 34 + ib32 * 2;
            ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
            half sh = half(float(*(device const half *)blk) * float(2 * ((qh >> 12) & 7) + 1));
            half delta = (qh & 0x8000) ? -0.125h : 0.125h;
            ushort gidx = (ushort)blk[2 + ib32 * 4 + lpack] | (((qh >> (3 * lpack)) & 7) << 8);
            *(threadgroup half4 *)(dstw1) = (half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta) * sh;
            *(threadgroup half4 *)(dstw1 + 4) = (half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta) * sh;
        } else {
            *(threadgroup half4 *)(dstw1) = half4(0.0h);
            *(threadgroup half4 *)(dstw1 + 4) = half4(0.0h);
        }
        MM64_LOAD_X_AND_MMA();
    }
    MM64_STORE_OUT();
}

kernel void q2_0_mm64_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 64 + sg_id * 16);
    if ((int)(tg_pos.x * 64) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 6;
    size_t row_bytes = (size_t)n_blocks * 18;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row0 = row_base + row_local;
    int row1 = row_base + 8 + row_local;
    bool valid0 = row0 < d.rows;
    bool valid1 = row1 < d.rows;
    int safe0 = valid0 ? row0 : (d.rows - 1);
    int safe1 = valid1 ? row1 : (d.rows - 1);
    int sr0 = d.split ? ((safe0 & 1) ? (half_rows + (safe0 >> 1)) : (safe0 >> 1)) : safe0;
    int sr1 = d.split ? ((safe1 & 1) ? (half_rows + (safe1 >> 1)) : (safe1 >> 1)) : safe1;
    device const uchar *wrow0 = (device const uchar *)d.raw + (size_t)sr0 * row_bytes;
    device const uchar *wrow1 = (device const uchar *)d.raw + (size_t)sr1 * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[64][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        int b = k0 >> 6;
        int hblk = (k0 >> 5) & 1;
        threadgroup half *dstw0 = &wtile[sg_id * 16 + row_local][lpack * 8];
        if (valid0) {
            device const uchar *blk = wrow0 + (size_t)b * 18;
            half sh = *(device const half *)blk;
            device const uchar *qp = blk + 2 + hblk * 8 + lpack * 2;
            uchar q0 = qp[0], q1 = qp[1];
            *(threadgroup half4 *)(dstw0) = half4(half((int)(q0 & 3) - 1), half((int)((q0 >> 2) & 3) - 1), half((int)((q0 >> 4) & 3) - 1), half((int)(q0 >> 6) - 1)) * sh;
            *(threadgroup half4 *)(dstw0 + 4) = half4(half((int)(q1 & 3) - 1), half((int)((q1 >> 2) & 3) - 1), half((int)((q1 >> 4) & 3) - 1), half((int)(q1 >> 6) - 1)) * sh;
        } else {
            *(threadgroup half4 *)(dstw0) = half4(0.0h);
            *(threadgroup half4 *)(dstw0 + 4) = half4(0.0h);
        }
        threadgroup half *dstw1 = &wtile[sg_id * 16 + 8 + row_local][lpack * 8];
        if (valid1) {
            device const uchar *blk = wrow1 + (size_t)b * 18;
            half sh = *(device const half *)blk;
            device const uchar *qp = blk + 2 + hblk * 8 + lpack * 2;
            uchar q0 = qp[0], q1 = qp[1];
            *(threadgroup half4 *)(dstw1) = half4(half((int)(q0 & 3) - 1), half((int)((q0 >> 2) & 3) - 1), half((int)((q0 >> 4) & 3) - 1), half((int)(q0 >> 6) - 1)) * sh;
            *(threadgroup half4 *)(dstw1 + 4) = half4(half((int)(q1 & 3) - 1), half((int)((q1 >> 2) & 3) - 1), half((int)((q1 >> 4) & 3) - 1), half((int)(q1 >> 6) - 1)) * sh;
        } else {
            *(threadgroup half4 *)(dstw1) = half4(0.0h);
            *(threadgroup half4 *)(dstw1 + 4) = half4(0.0h);
        }
        MM64_LOAD_X_AND_MMA();
    }
    MM64_STORE_OUT();
}

kernel void ggml_nvfp4_mm64_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    constant float *fp8_lut [[buffer(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 64 + sg_id * 16);
    if ((int)(tg_pos.x * 64) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 6;
    size_t row_bytes = (size_t)n_blocks * 36;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row0 = row_base + row_local;
    int row1 = row_base + 8 + row_local;
    bool valid0 = row0 < d.rows;
    bool valid1 = row1 < d.rows;
    int safe0 = valid0 ? row0 : (d.rows - 1);
    int safe1 = valid1 ? row1 : (d.rows - 1);
    int sr0 = d.split ? ((safe0 & 1) ? (half_rows + (safe0 >> 1)) : (safe0 >> 1)) : safe0;
    int sr1 = d.split ? ((safe1 & 1) ? (half_rows + (safe1 >> 1)) : (safe1 >> 1)) : safe1;
    device const uchar *wrow0 = (device const uchar *)d.raw + (size_t)sr0 * row_bytes;
    device const uchar *wrow1 = (device const uchar *)d.raw + (size_t)sr1 * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[64][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        int b = k0 >> 6;
        int hblk = (k0 >> 5) & 1;
        int sb = hblk * 2 + (lpack >> 1);
        int is_hi = lpack & 1;
        threadgroup half *dstw0 = &wtile[sg_id * 16 + row_local][lpack * 8];
        if (valid0) {
            device const uchar *blk = wrow0 + (size_t)b * 36;
            half sc = half(fp8_lut[blk[sb]]);
            device const uchar *q = blk + 4 + (sb << 3);
            uchar4 qa = *(device const uchar4 *)q;
            uchar4 qb = *(device const uchar4 *)(q + 4);
            if (!is_hi) {
                *(threadgroup half4 *)(dstw0) = half4(kE2M1_H[qa.x & 15], kE2M1_H[qa.y & 15], kE2M1_H[qa.z & 15], kE2M1_H[qa.w & 15]) * sc;
                *(threadgroup half4 *)(dstw0 + 4) = half4(kE2M1_H[qb.x & 15], kE2M1_H[qb.y & 15], kE2M1_H[qb.z & 15], kE2M1_H[qb.w & 15]) * sc;
            } else {
                *(threadgroup half4 *)(dstw0) = half4(kE2M1_H[qa.x >> 4], kE2M1_H[qa.y >> 4], kE2M1_H[qa.z >> 4], kE2M1_H[qa.w >> 4]) * sc;
                *(threadgroup half4 *)(dstw0 + 4) = half4(kE2M1_H[qb.x >> 4], kE2M1_H[qb.y >> 4], kE2M1_H[qb.z >> 4], kE2M1_H[qb.w >> 4]) * sc;
            }
        } else {
            *(threadgroup half4 *)(dstw0) = half4(0.0h);
            *(threadgroup half4 *)(dstw0 + 4) = half4(0.0h);
        }
        threadgroup half *dstw1 = &wtile[sg_id * 16 + 8 + row_local][lpack * 8];
        if (valid1) {
            device const uchar *blk = wrow1 + (size_t)b * 36;
            half sc = half(fp8_lut[blk[sb]]);
            device const uchar *q = blk + 4 + (sb << 3);
            uchar4 qa = *(device const uchar4 *)q;
            uchar4 qb = *(device const uchar4 *)(q + 4);
            if (!is_hi) {
                *(threadgroup half4 *)(dstw1) = half4(kE2M1_H[qa.x & 15], kE2M1_H[qa.y & 15], kE2M1_H[qa.z & 15], kE2M1_H[qa.w & 15]) * sc;
                *(threadgroup half4 *)(dstw1 + 4) = half4(kE2M1_H[qb.x & 15], kE2M1_H[qb.y & 15], kE2M1_H[qb.z & 15], kE2M1_H[qb.w & 15]) * sc;
            } else {
                *(threadgroup half4 *)(dstw1) = half4(kE2M1_H[qa.x >> 4], kE2M1_H[qa.y >> 4], kE2M1_H[qa.z >> 4], kE2M1_H[qa.w >> 4]) * sc;
                *(threadgroup half4 *)(dstw1 + 4) = half4(kE2M1_H[qb.x >> 4], kE2M1_H[qb.y >> 4], kE2M1_H[qb.z >> 4], kE2M1_H[qb.w >> 4]) * sc;
            }
        } else {
            *(threadgroup half4 *)(dstw1) = half4(0.0h);
            *(threadgroup half4 *)(dstw1 + 4) = half4(0.0h);
        }
        MM64_LOAD_X_AND_MMA();
    }
    MM64_STORE_OUT();
}

kernel void iq2_xxs_mm64_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 64 + sg_id * 16);
    if ((int)(tg_pos.x * 64) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 66;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row0 = row_base + row_local;
    int row1 = row_base + 8 + row_local;
    bool valid0 = row0 < d.rows;
    bool valid1 = row1 < d.rows;
    int safe0 = valid0 ? row0 : (d.rows - 1);
    int safe1 = valid1 ? row1 : (d.rows - 1);
    int sr0 = d.split ? ((safe0 & 1) ? (half_rows + (safe0 >> 1)) : (safe0 >> 1)) : safe0;
    int sr1 = d.split ? ((safe1 & 1) ? (half_rows + (safe1 >> 1)) : (safe1 >> 1)) : safe1;
    device const uchar *wrow0 = (device const uchar *)d.raw + (size_t)sr0 * row_bytes;
    device const uchar *wrow1 = (device const uchar *)d.raw + (size_t)sr1 * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[64][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        int b = k0 >> 8;
        int ib32 = (k0 >> 5) & 7;
        threadgroup half *dstw0 = &wtile[sg_id * 16 + row_local][lpack * 8];
        if (valid0) {
            device const uchar *blk = wrow0 + (size_t)b * 66;
            device const uchar *q2 = blk + 2 + ib32 * 8;
            uint aux = (uint)q2[4] | ((uint)q2[5] << 8) | ((uint)q2[6] << 16) | ((uint)q2[7] << 24);
            half db = half(float(*(device const half *)blk) * (0.5f + float(aux >> 28)) * 0.25f);
            uchar gidx = q2[lpack];
            uchar sg = kSignsIQ2XS[(aux >> (7 * lpack)) & 127];
            half4 ga = APPLY_SIGN4(half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]), sg, 0) * db;
            half4 gb = APPLY_SIGN4(half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]), sg, 4) * db;
            *(threadgroup half4 *)(dstw0) = ga;
            *(threadgroup half4 *)(dstw0 + 4) = gb;
        } else {
            *(threadgroup half4 *)(dstw0) = half4(0.0h);
            *(threadgroup half4 *)(dstw0 + 4) = half4(0.0h);
        }
        threadgroup half *dstw1 = &wtile[sg_id * 16 + 8 + row_local][lpack * 8];
        if (valid1) {
            device const uchar *blk = wrow1 + (size_t)b * 66;
            device const uchar *q2 = blk + 2 + ib32 * 8;
            uint aux = (uint)q2[4] | ((uint)q2[5] << 8) | ((uint)q2[6] << 16) | ((uint)q2[7] << 24);
            half db = half(float(*(device const half *)blk) * (0.5f + float(aux >> 28)) * 0.25f);
            uchar gidx = q2[lpack];
            uchar sg = kSignsIQ2XS[(aux >> (7 * lpack)) & 127];
            half4 ga = APPLY_SIGN4(half4(kIQ2XXSGrid[gidx][0], kIQ2XXSGrid[gidx][1], kIQ2XXSGrid[gidx][2], kIQ2XXSGrid[gidx][3]), sg, 0) * db;
            half4 gb = APPLY_SIGN4(half4(kIQ2XXSGrid[gidx][4], kIQ2XXSGrid[gidx][5], kIQ2XXSGrid[gidx][6], kIQ2XXSGrid[gidx][7]), sg, 4) * db;
            *(threadgroup half4 *)(dstw1) = ga;
            *(threadgroup half4 *)(dstw1 + 4) = gb;
        } else {
            *(threadgroup half4 *)(dstw1) = half4(0.0h);
            *(threadgroup half4 *)(dstw1 + 4) = half4(0.0h);
        }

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
            simdgroup_half8x8 ma0, ma1, mb;
            simdgroup_load(ma0, &wtile[sg_id * 16][ki * 8], 32, 0, false);
            simdgroup_load(ma1, &wtile[sg_id * 16 + 8][ki * 8], 32, 0, false);
            simdgroup_load(mb, &xtile[ki * 8][0], 32, 0, false);
            simdgroup_multiply_accumulate(a00, ma0, mb, a00);
            simdgroup_multiply_accumulate(a10, ma1, mb, a10);
            if (npanels > 1) {
                simdgroup_load(mb, &xtile[ki * 8][8], 32, 0, false);
                simdgroup_multiply_accumulate(a01, ma0, mb, a01);
                simdgroup_multiply_accumulate(a11, ma1, mb, a11);
            }
            if (npanels > 2) {
                simdgroup_load(mb, &xtile[ki * 8][16], 32, 0, false);
                simdgroup_multiply_accumulate(a02, ma0, mb, a02);
                simdgroup_multiply_accumulate(a12, ma1, mb, a12);
            }
            if (npanels > 3) {
                simdgroup_load(mb, &xtile[ki * 8][24], 32, 0, false);
                simdgroup_multiply_accumulate(a03, ma0, mb, a03);
                simdgroup_multiply_accumulate(a13, ma1, mb, a13);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base < d.rows) {
        simdgroup_store(a00, cs[sg_id][0], 8, 0, false);
        if (npanels > 1) simdgroup_store(a01, cs[sg_id][1], 8, 0, false);
        if (npanels > 2) simdgroup_store(a02, cs[sg_id][2], 8, 0, false);
        if (npanels > 3) simdgroup_store(a03, cs[sg_id][3], 8, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 8 && row_base + (int)lane < d.rows) {
            int orow = row_base + (int)lane;
            for (int bi = 0; bi < nb; bi++) {
                out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * d.gs;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (row_base + 8 < d.rows) {
            simdgroup_store(a10, cs[sg_id][0], 8, 0, false);
            if (npanels > 1) simdgroup_store(a11, cs[sg_id][1], 8, 0, false);
            if (npanels > 2) simdgroup_store(a12, cs[sg_id][2], 8, 0, false);
            if (npanels > 3) simdgroup_store(a13, cs[sg_id][3], 8, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 8 && row_base + 8 + (int)lane < d.rows) {
                int orow = row_base + 8 + (int)lane;
                for (int bi = 0; bi < nb; bi++) {
                    out_base[(size_t)bi * d.rows + orow] = cs[sg_id][bi >> 3][(int)lane * 8 + (bi & 7)] * d.gs;
                }
            }
        }
    }
}

kernel void iq2_xs_mm32_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if ((int)(tg_pos.x * 32) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 74;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < d.rows;
    int safe_row = valid ? row : (d.rows - 1);
    int sr = d.split ? ((safe_row & 1) ? (half_rows + (safe_row >> 1)) : (safe_row >> 1)) : safe_row;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        threadgroup half *dstw = &wtile[sg_id * 8 + row_local][lpack * 8];
        if (valid) {
            int b = k0 >> 8;
            int ib32 = (k0 >> 5) & 7;
            device const uchar *blk = wrow + (size_t)b * 74;
            uchar scb = blk[66 + ib32];
            half db = half(float(*(device const half *)blk) * (0.5f + float((lpack < 2) ? (scb & 0xf) : (scb >> 4))) * 0.25f);
            device const uchar *qp = blk + 2 + (ib32 * 4 + lpack) * 2;
            ushort q2 = (ushort)qp[0] | ((ushort)qp[1] << 8);
            ushort gidx = q2 & 511;
            uchar sg = kSignsIQ2XS[q2 >> 9];
            half4 ga = APPLY_SIGN4(half4(kIQ2XSGrid[gidx][0], kIQ2XSGrid[gidx][1], kIQ2XSGrid[gidx][2], kIQ2XSGrid[gidx][3]), sg, 0) * db;
            half4 gb = APPLY_SIGN4(half4(kIQ2XSGrid[gidx][4], kIQ2XSGrid[gidx][5], kIQ2XSGrid[gidx][6], kIQ2XSGrid[gidx][7]), sg, 4) * db;
            dstw[0] = ga.x; dstw[1] = ga.y; dstw[2] = ga.z; dstw[3] = ga.w;
            dstw[4] = gb.x; dstw[5] = gb.y; dstw[6] = gb.z; dstw[7] = gb.w;
        } else {
            for (int j = 0; j < 8; j++) dstw[j] = 0.0h;
        }
        MM32_LOAD_X_AND_MMA();
    }
    MM32_STORE_OUT();
}

kernel void iq2_s_mm32_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if ((int)(tg_pos.x * 32) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 82;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < d.rows;
    int safe_row = valid ? row : (d.rows - 1);
    int sr = d.split ? ((safe_row & 1) ? (half_rows + (safe_row >> 1)) : (safe_row >> 1)) : safe_row;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        threadgroup half *dstw = &wtile[sg_id * 8 + row_local][lpack * 8];
        if (valid) {
            int b = k0 >> 8;
            int ib32 = (k0 >> 5) & 7;
            device const uchar *blk = wrow + (size_t)b * 82;
            uchar scb = blk[74 + ib32];
            uchar qh = blk[66 + ib32];
            half db = half(float(*(device const half *)blk) * (0.5f + float((lpack < 2) ? (scb & 0xf) : (scb >> 4))) * 0.25f);
            ushort gidx = (ushort)blk[2 + ib32 * 4 + lpack] | (((ushort)(qh >> (2 * lpack)) & 3) << 8);
            uchar sg = blk[34 + ib32 * 4 + lpack];
            half4 ga = APPLY_SIGN4(half4(kIQ2SGrid[gidx][0], kIQ2SGrid[gidx][1], kIQ2SGrid[gidx][2], kIQ2SGrid[gidx][3]), sg, 0) * db;
            half4 gb = APPLY_SIGN4(half4(kIQ2SGrid[gidx][4], kIQ2SGrid[gidx][5], kIQ2SGrid[gidx][6], kIQ2SGrid[gidx][7]), sg, 4) * db;
            dstw[0] = ga.x; dstw[1] = ga.y; dstw[2] = ga.z; dstw[3] = ga.w;
            dstw[4] = gb.x; dstw[5] = gb.y; dstw[6] = gb.z; dstw[7] = gb.w;
        } else {
            for (int j = 0; j < 8; j++) dstw[j] = 0.0h;
        }
        MM32_LOAD_X_AND_MMA();
    }
    MM32_STORE_OUT();
}

kernel void ggml_nvfp4_mm32_id(
    device const MultiIDDesc *descs [[buffer(0)]],
    constant float *fp8_lut [[buffer(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row_base = (int)(tg_pos.x * 32 + sg_id * 8);
    if ((int)(tg_pos.x * 32) >= d.rows || d.nb <= 0) return;
    int cols = d.cols;
    int nb = d.nb < 32 ? d.nb : 32;
    int npanels = (nb + 7) >> 3;
    int half_rows = d.rows >> 1;
    int n_blocks = cols >> 6;
    size_t row_bytes = (size_t)n_blocks * 36;
    int row_local = (int)lane & 7;
    int lpack = (int)lane >> 3;
    int row = row_base + row_local;
    bool valid = row < d.rows;
    int safe_row = valid ? row : (d.rows - 1);
    int sr = d.split ? ((safe_row & 1) ? (half_rows + (safe_row >> 1)) : (safe_row >> 1)) : safe_row;
    device const uchar *wrow = (device const uchar *)d.raw + (size_t)sr * row_bytes;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    int tid = (int)(sg_id * 32 + lane);
    int x_bi = tid >> 2;
    int x_sub = tid & 3;
    bool x_valid = x_bi < nb;
    device const float *x_tok = x_base + (size_t)(x_valid ? x_bi : 0) * (size_t)cols;

    threadgroup half wtile[32][32];
    threadgroup half xtile[32][32];
    threadgroup float cs[4][4][64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int k0 = 0; k0 < cols; k0 += 32) {
        threadgroup half *dstw = &wtile[sg_id * 8 + row_local][lpack * 8];
        if (valid) {
            int b = k0 >> 6;
            int hblk = (k0 >> 5) & 1;
            int sb = hblk * 2 + (lpack >> 1);
            int is_hi = lpack & 1;
            device const uchar *blk = wrow + (size_t)b * 36;
            half sc = half(fp8_lut[blk[sb]]);
            device const uchar *q = blk + 4 + (sb << 3);
            uchar4 qa = *(device const uchar4 *)q;
            uchar4 qb = *(device const uchar4 *)(q + 4);
            if (!is_hi) {
                dstw[0] = kE2M1_H[qa.x & 15] * sc;
                dstw[1] = kE2M1_H[qa.y & 15] * sc;
                dstw[2] = kE2M1_H[qa.z & 15] * sc;
                dstw[3] = kE2M1_H[qa.w & 15] * sc;
                dstw[4] = kE2M1_H[qb.x & 15] * sc;
                dstw[5] = kE2M1_H[qb.y & 15] * sc;
                dstw[6] = kE2M1_H[qb.z & 15] * sc;
                dstw[7] = kE2M1_H[qb.w & 15] * sc;
            } else {
                dstw[0] = kE2M1_H[qa.x >> 4] * sc;
                dstw[1] = kE2M1_H[qa.y >> 4] * sc;
                dstw[2] = kE2M1_H[qa.z >> 4] * sc;
                dstw[3] = kE2M1_H[qa.w >> 4] * sc;
                dstw[4] = kE2M1_H[qb.x >> 4] * sc;
                dstw[5] = kE2M1_H[qb.y >> 4] * sc;
                dstw[6] = kE2M1_H[qb.z >> 4] * sc;
                dstw[7] = kE2M1_H[qb.w >> 4] * sc;
            }
        } else {
            for (int j = 0; j < 8; j++) dstw[j] = 0.0h;
        }
        MM32_LOAD_X_AND_MMA();
    }
    MM32_STORE_OUT();
}

struct MoEReduceParams {
    int n_tok;
    int hidden;
    int k;
};

kernel void gguf_moe_reduce(
    device const float *w2_base [[buffer(0)]],
    device const int *w2_slot [[buffer(1)]],
    device const float *tok_wt [[buffer(2)]],
    device float *out_base [[buffer(3)]],
    constant MoEReduceParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int d = (int)gid.x;
    int t = (int)gid.y;
    if (d >= p.hidden || t >= p.n_tok) return;
    float acc = 0.0f;
    int base = t * p.k;
    for (int j = 0; j < p.k; j++) {
        int s = w2_slot[base + j];
        if (s >= 0) acc = fma(tok_wt[base + j], w2_base[(size_t)s * (size_t)p.hidden + (size_t)d], acc);
    }
    out_base[(size_t)t * (size_t)p.hidden + (size_t)d] = acc;
}

kernel void iq1_s_mat_multi_id_1r(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row = (int)(tg_pos.x * 8 + sg_id);
    if (row >= d.rows) return;
    int half_rows = d.rows >> 1;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 50;
    device const uchar *raw = (device const uchar *)d.raw;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    device const uchar *w = raw + (size_t)sr * row_bytes;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk = w + (size_t)b * 50;
        float scale = float(*(device const half *)blk);
        device const uchar *qhp = blk + 34 + ib32 * 2;
        ushort qh = (ushort)qhp[0] | ((ushort)qhp[1] << 8);
        float dl = scale * float(2 * ((qh >> 12) & 7) + 1);
        half delta = (qh & 0x8000) ? -0.125h : 0.125h;
        half4 ga[4], gb[4];
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)blk[2 + ib32 * 4 + l] | (((qh >> (3 * l)) & 7) << 8);
            ga[l] = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta;
            gb[l] = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta;
        }
        for (int bi = 0; bi < nb; bi++) {
            float s = 0.0f;
            for (int l = 0; l < 4; l++) {
                device const float *x = x_base + (size_t)bi * cols + j0 + l * 8;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                s += float(dot(ga[l], x0)) + float(dot(gb[l], x1));
            }
            acc[bi] = fma(s, dl, acc[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v = simd_sum(acc[bi]) * d.gs;
        if (lane == 0) out_base[(size_t)bi * d.rows + row] = v;
    }
}

kernel void q2_0_mat_multi_id_1r(
    device const MultiIDDesc *descs [[buffer(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    MultiIDDesc d = descs[tg_pos.y];
    int row = (int)(tg_pos.x * 4 + sg_id);
    if (row >= d.rows) return;
    int half_rows = d.rows >> 1;
    int sr = d.split ? ((row & 1) ? (half_rows + (row >> 1)) : (row >> 1)) : row;
    int cols = d.cols;
    int nb = d.nb < 8 ? d.nb : 8;
    int n_blocks = cols >> 6;
    int n_sub = n_blocks << 2;
    size_t row_bytes = (size_t)n_blocks * 18;
    device const uchar *raw = (device const uchar *)d.raw;
    device const float *x_base = (device const float *)d.x;
    device float *out_base = (device float *)d.out;
    device const uchar *w = raw + (size_t)sr * row_bytes;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 2;
        int sb = idx & 3;
        int j0 = (b << 6) + (sb << 4);
        device const uchar *blk = w + (size_t)b * 18;
        float scale = float(*(device const half *)blk);
        uchar4 q = *(device const uchar4 *)(blk + 2 + sb * 4);
        half4 a = half4((int)(q.x & 3) - 1, (int)((q.x >> 2) & 3) - 1, (int)((q.x >> 4) & 3) - 1, (int)(q.x >> 6) - 1);
        half4 bv = half4((int)(q.y & 3) - 1, (int)((q.y >> 2) & 3) - 1, (int)((q.y >> 4) & 3) - 1, (int)(q.y >> 6) - 1);
        half4 c = half4((int)(q.z & 3) - 1, (int)((q.z >> 2) & 3) - 1, (int)((q.z >> 4) & 3) - 1, (int)(q.z >> 6) - 1);
        half4 dv = half4((int)(q.w & 3) - 1, (int)((q.w >> 2) & 3) - 1, (int)((q.w >> 4) & 3) - 1, (int)(q.w >> 6) - 1);
        for (int bi = 0; bi < nb; bi++) {
            device const float *x = x_base + (size_t)bi * cols + j0;
            half4 x0 = half4(*(device const float4 *)(x));
            half4 x1 = half4(*(device const float4 *)(x + 4));
            half4 x2 = half4(*(device const float4 *)(x + 8));
            half4 x3 = half4(*(device const float4 *)(x + 12));
            half s = dot(a, x0) + dot(bv, x1) + dot(c, x2) + dot(dv, x3);
            acc[bi] = fma(float(s), scale, acc[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v = simd_sum(acc[bi]) * d.gs;
        if (lane == 0) out_base[(size_t)bi * d.rows + row] = v;
    }
}

kernel void iq2_xs_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant GGMLMultiParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = p.cols;
    int nb = p.nb < 8 ? p.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 74;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk0 = w0 + (size_t)b * 74;
        float d0 = float(*(device const half *)blk0);
        uchar sc0b = blk0[66 + ib32];
        float db00 = d0 * (0.5f + float(sc0b & 0xf)) * 0.25f;
        float db01 = d0 * (0.5f + float(sc0b >> 4)) * 0.25f;
        half4 ga0[4], gb0[4];
        uchar sg0[4];
        for (int l = 0; l < 4; l++) {
            device const uchar *qp = blk0 + 2 + (ib32 * 4 + l) * 2;
            ushort q2 = (ushort)qp[0] | ((ushort)qp[1] << 8);
            ushort gidx = q2 & 511;
            sg0[l] = kSignsIQ2XS[q2 >> 9];
            ga0[l] = half4(kIQ2XSGrid[gidx][0], kIQ2XSGrid[gidx][1], kIQ2XSGrid[gidx][2], kIQ2XSGrid[gidx][3]);
            gb0[l] = half4(kIQ2XSGrid[gidx][4], kIQ2XSGrid[gidx][5], kIQ2XSGrid[gidx][6], kIQ2XSGrid[gidx][7]);
        }
        float db10 = 0.0f, db11 = 0.0f;
        half4 ga1[4], gb1[4];
        uchar sg1[4];
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 74;
            float d1 = float(*(device const half *)blk1);
            uchar sc1b = blk1[66 + ib32];
            db10 = d1 * (0.5f + float(sc1b & 0xf)) * 0.25f;
            db11 = d1 * (0.5f + float(sc1b >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                device const uchar *qp = blk1 + 2 + (ib32 * 4 + l) * 2;
                ushort q2 = (ushort)qp[0] | ((ushort)qp[1] << 8);
                ushort gidx = q2 & 511;
                sg1[l] = kSignsIQ2XS[q2 >> 9];
                ga1[l] = half4(kIQ2XSGrid[gidx][0], kIQ2XSGrid[gidx][1], kIQ2XSGrid[gidx][2], kIQ2XSGrid[gidx][3]);
                gb1[l] = half4(kIQ2XSGrid[gidx][4], kIQ2XSGrid[gidx][5], kIQ2XSGrid[gidx][6], kIQ2XSGrid[gidx][7]);
            }
        }
        for (int bi = 0; bi < nb; bi++) {
            for (int l = 0; l < 4; l++) {
                int j = j0 + l * 8;
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                float s0 = float(dot(APPLY_SIGN4(ga0[l], sg0[l], 0), x0)) + float(dot(APPLY_SIGN4(gb0[l], sg0[l], 4), x1));
                acc0[bi] = fma(s0, (l < 2) ? db00 : db01, acc0[bi]);
                if (has_r1) {
                    float s1 = float(dot(APPLY_SIGN4(ga1[l], sg1[l], 0), x0)) + float(dot(APPLY_SIGN4(gb1[l], sg1[l], 4), x1));
                    acc1[bi] = fma(s1, (l < 2) ? db10 : db11, acc1[bi]);
                }
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * p.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

kernel void iq2_s_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant GGMLMultiParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = p.cols;
    int nb = p.nb < 8 ? p.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 82;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk0 = w0 + (size_t)b * 82;
        float d0 = float(*(device const half *)blk0);
        uchar sc0b = blk0[74 + ib32];
        uchar qh0 = blk0[66 + ib32];
        float db00 = d0 * (0.5f + float(sc0b & 0xf)) * 0.25f;
        float db01 = d0 * (0.5f + float(sc0b >> 4)) * 0.25f;
        half4 ga0[4], gb0[4];
        uchar sg0[4];
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)blk0[2 + ib32 * 4 + l] | (((ushort)(qh0 >> (2 * l)) & 3) << 8);
            sg0[l] = blk0[34 + ib32 * 4 + l];
            ga0[l] = half4(kIQ2SGrid[gidx][0], kIQ2SGrid[gidx][1], kIQ2SGrid[gidx][2], kIQ2SGrid[gidx][3]);
            gb0[l] = half4(kIQ2SGrid[gidx][4], kIQ2SGrid[gidx][5], kIQ2SGrid[gidx][6], kIQ2SGrid[gidx][7]);
        }
        float db10 = 0.0f, db11 = 0.0f;
        half4 ga1[4], gb1[4];
        uchar sg1[4];
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 82;
            float d1 = float(*(device const half *)blk1);
            uchar sc1b = blk1[74 + ib32];
            uchar qh1 = blk1[66 + ib32];
            db10 = d1 * (0.5f + float(sc1b & 0xf)) * 0.25f;
            db11 = d1 * (0.5f + float(sc1b >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                ushort gidx = (ushort)blk1[2 + ib32 * 4 + l] | (((ushort)(qh1 >> (2 * l)) & 3) << 8);
                sg1[l] = blk1[34 + ib32 * 4 + l];
                ga1[l] = half4(kIQ2SGrid[gidx][0], kIQ2SGrid[gidx][1], kIQ2SGrid[gidx][2], kIQ2SGrid[gidx][3]);
                gb1[l] = half4(kIQ2SGrid[gidx][4], kIQ2SGrid[gidx][5], kIQ2SGrid[gidx][6], kIQ2SGrid[gidx][7]);
            }
        }
        for (int bi = 0; bi < nb; bi++) {
            for (int l = 0; l < 4; l++) {
                int j = j0 + l * 8;
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                float s0 = float(dot(APPLY_SIGN4(ga0[l], sg0[l], 0), x0)) + float(dot(APPLY_SIGN4(gb0[l], sg0[l], 4), x1));
                acc0[bi] = fma(s0, (l < 2) ? db00 : db01, acc0[bi]);
                if (has_r1) {
                    float s1 = float(dot(APPLY_SIGN4(ga1[l], sg1[l], 0), x0)) + float(dot(APPLY_SIGN4(gb1[l], sg1[l], 4), x1));
                    acc1[bi] = fma(s1, (l < 2) ? db10 : db11, acc1[bi]);
                }
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * p.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}

kernel void iq1_s_mat_multi(
    device const uchar *raw [[buffer(0)]],
    device const float *x_base [[buffer(1)]],
    device float *out_base [[buffer(2)]],
    constant GGMLMultiParams &p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int r0 = (int)(tg_id * 8 + sg_id * 2);
    if (r0 >= p.rows) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < p.rows);
    int half_rows = p.rows >> 1;
    int sr0 = p.split_gate_up ? ((r0 & 1) ? (half_rows + (r0 >> 1)) : (r0 >> 1)) : r0;
    int sr1 = p.split_gate_up ? ((r1 & 1) ? (half_rows + (r1 >> 1)) : (r1 >> 1)) : r1;
    int cols = p.cols;
    int nb = p.nb < 8 ? p.nb : 8;
    int n_blocks = cols >> 8;
    int n_sub = n_blocks << 3;
    size_t row_bytes = (size_t)n_blocks * 50;
    device const uchar *w0 = raw + (size_t)sr0 * row_bytes;
    device const uchar *w1 = has_r1 ? (raw + (size_t)sr1 * row_bytes) : w0;

    float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = (int)lane; idx < n_sub; idx += 32) {
        int b = idx >> 3;
        int ib32 = idx & 7;
        int j0 = (b << 8) + (ib32 << 5);
        device const uchar *blk0 = w0 + (size_t)b * 50;
        float d0 = float(*(device const half *)blk0);
        device const uchar *qhp0 = blk0 + 34 + ib32 * 2;
        ushort qh0 = (ushort)qhp0[0] | ((ushort)qhp0[1] << 8);
        float dl0 = d0 * float(2 * ((qh0 >> 12) & 7) + 1);
        half delta0 = (qh0 & 0x8000) ? -0.125h : 0.125h;
        half4 ga0[4], gb0[4];
        for (int l = 0; l < 4; l++) {
            ushort gidx = (ushort)blk0[2 + ib32 * 4 + l] | (((qh0 >> (3 * l)) & 7) << 8);
            ga0[l] = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta0;
            gb0[l] = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta0;
        }
        float dl1 = 0.0f;
        half4 ga1[4], gb1[4];
        if (has_r1) {
            device const uchar *blk1 = w1 + (size_t)b * 50;
            float d1 = float(*(device const half *)blk1);
            device const uchar *qhp1 = blk1 + 34 + ib32 * 2;
            ushort qh1 = (ushort)qhp1[0] | ((ushort)qhp1[1] << 8);
            dl1 = d1 * float(2 * ((qh1 >> 12) & 7) + 1);
            half delta1 = (qh1 & 0x8000) ? -0.125h : 0.125h;
            for (int l = 0; l < 4; l++) {
                ushort gidx = (ushort)blk1[2 + ib32 * 4 + l] | (((qh1 >> (3 * l)) & 7) << 8);
                ga1[l] = half4(kIQ1SGrid[gidx][0], kIQ1SGrid[gidx][1], kIQ1SGrid[gidx][2], kIQ1SGrid[gidx][3]) + delta1;
                gb1[l] = half4(kIQ1SGrid[gidx][4], kIQ1SGrid[gidx][5], kIQ1SGrid[gidx][6], kIQ1SGrid[gidx][7]) + delta1;
            }
        }
        for (int bi = 0; bi < nb; bi++) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int l = 0; l < 4; l++) {
                int j = j0 + l * 8;
                device const float *x = x_base + (size_t)bi * cols + j;
                half4 x0 = half4(*(device const float4 *)(x));
                half4 x1 = half4(*(device const float4 *)(x + 4));
                s0 += float(dot(ga0[l], x0)) + float(dot(gb0[l], x1));
                if (has_r1) s1 += float(dot(ga1[l], x0)) + float(dot(gb1[l], x1));
            }
            acc0[bi] = fma(s0, dl0, acc0[bi]);
            if (has_r1) acc1[bi] = fma(s1, dl1, acc1[bi]);
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        float v0 = simd_sum(acc0[bi]) * p.gs;
        float v1 = has_r1 ? simd_sum(acc1[bi]) * p.gs : 0.0f;
        if (lane == 0) {
            out_base[(size_t)bi * p.rows + r0] = v0;
            if (has_r1) out_base[(size_t)bi * p.rows + r1] = v1;
        }
    }
}
