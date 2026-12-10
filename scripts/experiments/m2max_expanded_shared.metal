// The driver supplies the unmodified production Q4 loader and 64x32 tile core.
kernel void measured_q4(
    device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
    device const uchar *b [[buffer(2)]], device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]], constant uint3 &shape [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float scratch[2u * 32u * 36u];
    const uint tiles = shape.z / 32u;
    mk_q4_g64_prefill_64x32_bk64_f16f32_core(
        w, s, b, x, shape.y, y, shape.z, 0, 0, 0, shape.x, shape.y, shape.z,
        (gid / tiles) * 64u, (gid % tiles) * 32u, tid, simd, lane, scratch);
}

// Tiles have 32 output features by 64 coefficients. Addressing matches the MMA load.
kernel void expand_q4(
    device const uchar *w [[buffer(0)]], device const ushort *s [[buffer(1)]],
    device const ushort *b [[buffer(2)]], device float *weights [[buffer(3)]],
    uint idx [[thread_position_in_grid]]) {
    constexpr uint hidden = 2048u;
    const uint tile = idx / (32u * 64u), cell = idx % (32u * 64u);
    const uint out = (tile / (hidden / 64u)) * 32u + cell / 64u;
    const uint col = (tile % (hidden / 64u)) * 64u + cell % 64u;
    const uint group = out * (hidden / 64u) + col / 64u;
    const uint byte = w[(out * hidden + col) / 2u];
    const uint code = (byte >> ((col & 1u) * 4u)) & 15u;
    weights[idx] = fma(float(code), as_type<float>(uint(s[group]) << 16),
                        as_type<float>(uint(b[group]) << 16));
}

kernel void measured_expanded(
    device const float *w [[buffer(0)]], device const float *x [[buffer(3)]],
    device float *y [[buffer(4)]], constant uint3 &shape [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint hidden = 2048u;
    const uint tile_col = gid % (shape.z / 32u), row = (gid / (shape.z / 32u)) * 64u + simd * 32u;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    simdgroup_float8x8 accum[4][4];
    MK_UNROLL for (uint i = 0; i < 4; ++i)
        MK_UNROLL for (uint j = 0; j < 4; ++j)
            accum[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint block = 0; block < hidden / 64u; ++block) {
        device const float *tile = w + (tile_col * (hidden / 64u) + block) * (32u * 64u);
        MK_UNROLL for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            MK_UNROLL for (uint i = 0; i < 4; ++i) {
                const uint r = min(row + 8u * i + sm, shape.x - 1u);
                const float2 v = *reinterpret_cast<const device float2 *>(x + r * hidden + block * 64u + kk + sn);
                a[i].thread_elements()[0] = v.x;
                a[i].thread_elements()[1] = v.y;
            }
            MK_UNROLL for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], tile + j * 8u * 64u + kk, 64, ulong2(0), true);
            MK_UNROLL for (uint i = 0; i < 4; ++i)
                MK_UNROLL for (uint j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(accum[i][j], a[i], b[j], accum[i][j]);
        }
    }
    MK_UNROLL for (uint i = 0; i < 4; ++i) {
        const uint r = row + 8u * i + sm;
        if (r >= shape.x) continue;
        MK_UNROLL for (uint j = 0; j < 4; ++j) {
            const uint out = r * shape.z + tile_col * 32u + j * 8u + sn;
            y[out] = accum[i][j].thread_elements()[0];
            y[out + 1u] = accum[i][j].thread_elements()[1];
        }
    }
}
