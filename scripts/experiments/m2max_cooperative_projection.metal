// The CPU owns leading output columns; the remaining columns use the production tile.
kernel void cooperative_q4(
    device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
    device const uchar *b [[buffer(2)]], device const float *input [[buffer(3)]],
    device float *output [[buffer(4)]], constant uint2 &shape [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint input_width = 2048, output_width = 8192;
    const uint columns = (output_width - shape.y) / 32;
    alignas(16) threadgroup float scratch[2u * 32u * 36u];
    mk_q4_g64_prefill_64x32_bk64_f16f32_core(
        w, s, b, input, input_width, output, output_width, 0, 0, 0,
        shape.x, input_width, output_width, (gid / columns) * 64u,
        shape.y + (gid % columns) * 32u, tid, simd, lane, scratch);
}
