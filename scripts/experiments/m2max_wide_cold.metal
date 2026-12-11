// Each group reconstructs a 32-column Q4 weight tile once for 128 prompt rows.
// Each of its four SIMD groups owns 32 rows with the reference FP32 reduction.
#ifdef EVONINFER_QWEN4_M2MAX
kernel void mk_evon_m2_q4_shared_128x32(
    device const uchar *weights [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &params [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint thread_id [[thread_index_in_threadgroup]]) {
    constexpr uint K = 2048, tile_rows = 128, tile_cols = 32, stride = 36;
    const uint row_tiles = (params.p.rows + tile_rows - 1) / tile_rows;
    uint matrix = 0;
    for (; matrix + 1 < params.count; ++matrix) {
        const uint tiles = ((params.mat[matrix].m + tile_cols - 1) / tile_cols) * row_tiles;
        if (group < tiles) break;
        group -= tiles;
    }
    constant MKMat &m = params.mat[matrix];
    const uint col_tiles = (m.m + tile_cols - 1) / tile_cols;
    const uint first_row = group / col_tiles * tile_rows;
    const uint first_col = group % col_tiles * tile_cols;
    const uint quad = lane / 4;
    const uint row_lane = (quad & 4u) + (lane / 2u) % 4u;
    const uint col_lane = (quad & 2u) * 2u + (lane % 2u) * 2u;
    device const float *input[4];
    simdgroup_float8x8 sum[4][4];
    MK_UNROLL for (uint i = 0; i < 4; ++i) {
        const uint row = min(first_row + simd * 32 + i * 8 + row_lane, params.p.rows - 1);
        input[i] = arena + params.p.x + ulong(params.p.row0 + row) * params.p.xs + col_lane;
        MK_UNROLL for (uint j = 0; j < 4; ++j)
            sum[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    const uint weight_row = thread_id / 4, weight_col = (thread_id % 4) * 8;
    const uint output_col = min(first_col + weight_row, m.m - 1);
    device const uint *code = reinterpret_cast<device const uint *>(
        weights + m.w + ulong(output_col) * (K / 2) + weight_col / 2);
    const uint part = lane % 4, leader = lane & ~3u;
    device const ushort *affine = reinterpret_cast<device const ushort *>(
        weights + (part == 0 ? m.s : m.b) + ulong(output_col) * (K / 64) * 2);
    alignas(16) threadgroup float tiles[2 * tile_cols * stride];
    threadgroup float *target = tiles + weight_row * stride + weight_col;
    uint first = code[0], second = code[4];
    float field = part < 2 ? as_type<float>(uint(affine[0]) << 16) : 0;
    float scale = simd_shuffle(field, leader), bias = simd_shuffle(field, leader + 1);
    m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(target), first, scale, bias);
    for (uint k = 0; k < K; k += 64) {
        MK_UNROLL for (uint bank = 0; bank < 2; ++bank) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *read_tile = tiles + bank * tile_cols * stride;
            MK_UNROLL for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a[4], b[4];
                MK_UNROLL for (uint i = 0; i < 4; ++i) {
                    const float2 v = *reinterpret_cast<device const float2 *>(input[i] + k + bank * 32 + kk);
                    a[i].thread_elements()[0] = v.x;
                    a[i].thread_elements()[1] = v.y;
                }
                MK_UNROLL for (uint j = 0; j < 4; ++j)
                    simdgroup_load(b[j], read_tile + 8 * j * stride + kk, stride, ulong2(0), true);
                MK_UNROLL for (uint i = 0; i < 4; ++i)
                    MK_UNROLL for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(sum[i][j], a[i], b[j], sum[i][j]);
            }
            if (bank == 0) {
                m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(target + tile_cols * stride),
                                 second, scale, bias);
                if (k + 64 < K) {
                    first = code[(k + 64) / 8];
                    second = code[(k + 96) / 8];
                    field = part < 2 ? as_type<float>(uint(affine[(k + 64) / 64]) << 16) : 0;
                    scale = simd_shuffle(field, leader);
                    bias = simd_shuffle(field, leader + 1);
                }
            } else if (k + 64 < K) {
                m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(target), first, scale, bias);
            }
        }
    }
    MK_UNROLL for (uint i = 0; i < 4; ++i) {
        const uint row = first_row + simd * 32 + i * 8 + row_lane;
        if (row >= params.p.rows) continue;
        device float *out = arena + m.y + ulong(params.p.row0 + row) * m.ys;
        MK_UNROLL for (uint j = 0; j < 4; ++j) {
            const uint col = first_col + 8 * j + col_lane;
            if (col < m.m) out[col] = sum[i][j].thread_elements()[0];
            if (col + 1 < m.m) out[col + 1] = sum[i][j].thread_elements()[1];
        }
    }
}
#endif
