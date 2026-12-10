// Reconstruct at FP32 precision, round once on the store to threadgroup
// memory, and use half operands with FP32 accumulators in the sorted gate.
inline void evon_m2_half_q4(threadgroup half4 *dst, uint word, float scale, float bias) {
    const uchar4 bytes = as_type<uchar4>(word);
    const float4 lo = fma(float4(bytes & uchar4(15u)), float4(scale), float4(bias));
    const float4 hi = fma(float4(bytes >> 4u), float4(scale), float4(bias));
    dst[0] = half4(lo.x, hi.x, lo.y, hi.y);
    dst[1] = half4(lo.z, hi.z, lo.w, hi.w);
}
