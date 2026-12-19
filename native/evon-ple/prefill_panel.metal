// AX-03 source experiment. Append to the pinned GGML Metal source.
// A projection owns two temporary panels for its current prompt chunk.
// Store rows in 8x8 tiles with contiguous K fragments for a group of eight rows.
inline uint evon_tile(uint row, uint col, uint width) {
    return (row & ~7u)*width + (col & ~7u)*8 + (row & 7u)*8 + (col & 7u);
}

template<typename Block, ushort Pieces,
         void (*expand)(device const Block *, short, thread half4x4 &)>
kernel void evon_expand(constant uint & k, device const char * w,
                        device half * a, uint id [[thread_position_in_grid]]) {
    half4x4 p;
    expand((device const Block *)w + id/Pieces, short(id % Pieces), p);
    const uint offset = evon_tile(id*16/k, id*16%k, k);
    FOR_UNROLL (short i=0; i<4; ++i) {
        *(device half4 *)(a + offset + 64*(i/2) + 4*(i%2)) = p[i];
    }
}

typedef decltype(evon_expand<block_q4_K, 16, dequantize_q4_K>) evon_unpack;
template [[host_name("evon_expand_q4_K")]] kernel evon_unpack evon_expand<block_q4_K, 16, dequantize_q4_K>;
template [[host_name("evon_expand_q5_K")]] kernel evon_unpack evon_expand<block_q5_K, 16, dequantize_q5_K>;
template [[host_name("evon_expand_q8_0")]] kernel evon_unpack evon_expand<block_q8_0, 2, dequantize_q8_0>;

kernel void evon_input(constant uint & k, device const float4 * x,
                       device half * b, uint id [[thread_position_in_grid]]) {
    *(device half4 *)(b + evon_tile(id*4/k, id*4%k, k)) = half4(x[id]);
}

// One SIMD group owns an entire 32 by R output tile. No shared panel or
// cross-group barrier. Preserve the pinned accumulation order along K.
template<ushort R>
kernel void evon_project(constant uint2 & shape, device const half * a,
                         device const half * b, device float * c,
                         uint3 block [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint k = shape.x;
    const uint channels = shape.y;
    const uint col = block.x*64 + (sg%2)*32;
    const uint row = block.y*(2*R) + (sg/2)*R;
    simdgroup_float8x8 acc[4*(R/8)];
    FOR_UNROLL (short i=0; i<4*(R/8); ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    #pragma clang loop unroll_count(4)
    for (uint d=0; d<k; d+=8) {
        simdgroup_half8x8 w[4], x[R/8];
        FOR_UNROLL (short i=0; i<4; ++i) {
            simdgroup_load(w[i], a + (col+8*i)*k + d*8, 8, 0, true);
        }
        FOR_UNROLL (short i=0; i<R/8; ++i) {
            simdgroup_load(x[i], b + (row+8*i)*k + d*8, 8, 0, false);
        }
        FOR_UNROLL (short i=0; i<4*(R/8); ++i) {
            simdgroup_multiply_accumulate(acc[i], x[i/4], w[i%4], acc[i]);
        }
    }
    FOR_UNROLL (short i=0; i<4*(R/8); ++i) {
        simdgroup_store(acc[i], c + (row+8*(i/4))*channels + col+8*(i%4), channels, 0, false);
    }
}

typedef decltype(evon_project<16>) evon_project_t;
template [[host_name("evon_project_16")]] kernel evon_project_t evon_project<16>;
template [[host_name("evon_project_32")]] kernel evon_project_t evon_project<32>;
