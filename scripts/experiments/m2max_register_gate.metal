// Included before the production sorted-64 entry point in the experimental build.
// Each SIMD group owns up to 16 routed rows and 16 output channels. The
// transposed Q4 weight fragments stay in registers across both activation tiles.
inline float2 evon_m2_bf16_rows(device const uchar *base, ulong pos, uint stride) {
    return float2(m1_ld_pbf16(base + pos), m1_ld_pbf16(base + pos + stride));
}

inline float2 evon_m2_q4_rows(device const uchar *base, uint stride, uint word,
                              uint shift, float2 scale, float2 bias) {
    const uint2 packed(m1_ld_u1_pu4(base + word * 4u),
                       m1_ld_u1_pu4(base + stride + word * 4u));
    return fma(float2((packed >> shift) & 15u), scale, bias);
}

inline void evon_m2_register_gate(device const uchar *gate, device const uchar *up,
                                  device const float *x, device const uint *routes,
                                  device float *out, constant MKX &mx,
                                  uint group, uint simd, uint lane) {
    constexpr uint hidden = 2048u, width = 512u, tile = 16u;
    constexpr uint weight_stride = hidden / 2u, coeff_stride = (hidden / 64u) * 2u;
    const uint index = group / (width / tile);
    if (index >= routes[0]) return;
    const uint count = routes[1u + 2u * mx.p.pad_k + index];
    const uint first = simd * 16u;
    if (first >= count) return;
    const uint start = routes[1u + mx.p.pad_k + index];
    const uint expert = routes[1u + index];
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint col = (group % (width / tile)) * tile + fc;
    const bool second = first + 8u < count;
    const device float *x0 = x + ulong(start + min(first + fr, count - 1u)) * hidden + fc;
    const device float *x1 = x + ulong(start + min(first + 8u + fr, count - 1u)) * hidden + fc;
    simdgroup_float8x8 cg[2][2], cu[2][2];
    MK_UNROLL for (uint i = 0; i < 2; ++i)
        MK_UNROLL for (uint j = 0; j < 2; ++j) {
            cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (uint k = 0; k < hidden; k += 64u) {
        float2 sg[2], bg[2], su[2], bu[2];
        device const uchar *gw[2], *uw[2];
        MK_UNROLL for (uint j = 0; j < 2; ++j) {
            const ulong row = ulong(expert) * width + col + 8u * j;
            const ulong c = row * coeff_stride + (k / 64u) * 2u;
            const ulong w = row * weight_stride + k / 2u;
            sg[j] = evon_m2_bf16_rows(gate, mx.mat[0].s + c, coeff_stride);
            bg[j] = evon_m2_bf16_rows(gate, mx.mat[0].b + c, coeff_stride);
            su[j] = evon_m2_bf16_rows(up, mx.mat[1].s + c, coeff_stride);
            bu[j] = evon_m2_bf16_rows(up, mx.mat[1].b + c, coeff_stride);
            gw[j] = gate + mx.mat[0].w + w;
            uw[j] = up + mx.mat[1].w + w;
        }
        MK_UNROLL for (uint block = 0; block < 8; ++block) {
            simdgroup_float8x8 a0, a1;
            const float2 lo = *reinterpret_cast<device const float2 *>(x0 + k + block * 8u);
            a0.thread_elements()[0] = lo.x; a0.thread_elements()[1] = lo.y;
            if (second) {
                const float2 hi = *reinterpret_cast<device const float2 *>(x1 + k + block * 8u);
                a1.thread_elements()[0] = hi.x; a1.thread_elements()[1] = hi.y;
            }
            MK_UNROLL for (uint j = 0; j < 2; ++j) {
                simdgroup_float8x8 g, u;
                const float2 g2 = evon_m2_q4_rows(gw[j], weight_stride, block, fr * 4u, sg[j], bg[j]);
                const float2 u2 = evon_m2_q4_rows(uw[j], weight_stride, block, fr * 4u, su[j], bu[j]);
                g.thread_elements()[0] = g2.x; g.thread_elements()[1] = g2.y;
                u.thread_elements()[0] = u2.x; u.thread_elements()[1] = u2.y;
                simdgroup_multiply_accumulate(cg[0][j], a0, g, cg[0][j]);
                simdgroup_multiply_accumulate(cu[0][j], a0, u, cu[0][j]);
                if (second) {
                    simdgroup_multiply_accumulate(cg[1][j], a1, g, cg[1][j]);
                    simdgroup_multiply_accumulate(cu[1][j], a1, u, cu[1][j]);
                }
            }
        }
    }
    MK_UNROLL for (uint i = 0; i < 2; ++i) {
        const uint local_row = first + i * 8u + fr;
        if (local_row < count) {
            device float *dest = out + mx.p.y + ulong(mx.p.row0) * mx.p.ys
                               + ulong(start + local_row) * width + col;
            MK_UNROLL for (uint j = 0; j < 2; ++j) {
                const float g0 = cg[i][j].thread_elements()[0], g1 = cg[i][j].thread_elements()[1];
                dest[8u*j] = (g0 * mk_sigmoid(g0)) * cu[i][j].thread_elements()[0];
                dest[8u*j + 1u] = (g1 * mk_sigmoid(g1)) * cu[i][j].thread_elements()[1];
            }
        }
    }
}
