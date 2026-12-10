// Only the private activation and result addresses vary across conversations.
// The shared 2048-wide Q4 reduction is the production FP32 SIMD matrix operation.
kernel void direct_slot_projection(
    device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
    device const uchar *b [[buffer(2)]], device const float *x0 [[buffer(3)]],
    device const float *x1 [[buffer(4)]], device const float *x2 [[buffer(5)]],
    device const float *x3 [[buffer(6)]], device float *y0 [[buffer(7)]],
    device float *y1 [[buffer(8)]], device float *y2 [[buffer(9)]],
    device float *y3 [[buffer(10)]], constant uint4 &ends [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float scratch[2u * 32u * 36u];
    constexpr uint K = 2048u, N = 8192u, tiles = N / 32u;
    evon_m2_private_q4_tile(w, s, b, x0, x1, x2, x3, y0, y1, y2, y3, ends,
        0ul, 0ul, 0ul, ends.w, K, N, (gid / tiles) * 64u, (gid % tiles) * 32u,
        lid, simd, lane, scratch);
}
