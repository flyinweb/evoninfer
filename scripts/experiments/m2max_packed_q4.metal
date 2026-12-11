// Each half2 carries the two 4-bit codes 16 bits apart in the packed word.
// 1024 + [0, 15] and its subtraction are exactly representable in FP16.
// Convert the code to FP32 before applying the original BF16 affine transform.
inline float2 evon_m2_code_pair(uint bits) {
    const half2 codes = as_type<half2>((bits & 0x000f000fu) | 0x64006400u);
    return float2(codes - half2(1024.0h));
}

inline void evon_m2_packed_q4(threadgroup float4 *dst, uint word, float scale, float bias) {
    const float2 a = fma(evon_m2_code_pair(word), float2(scale), float2(bias));
    const float2 b = fma(evon_m2_code_pair(word >> 4u), float2(scale), float2(bias));
    const float2 c = fma(evon_m2_code_pair(word >> 8u), float2(scale), float2(bias));
    const float2 d = fma(evon_m2_code_pair(word >> 12u), float2(scale), float2(bias));
    dst[0] = float4(a.x, b.x, c.x, d.x);
    dst[1] = float4(a.y, b.y, c.y, d.y);
}
