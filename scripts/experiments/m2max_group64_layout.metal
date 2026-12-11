#include <metal_stdlib>
using namespace metal;

// Four affine groups share one 144-byte tile. Its base stays 16-byte aligned.
// Copy all nibbles and both BF16 bit patterns exactly once at model load.
kernel void pack_groups(device const uint *words [[buffer(0)]],
                        device const ushort *scales [[buffer(1)]],
                        device const ushort *biases [[buffer(2)]],
                        device uint *packed [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    const uint tile = i / 36u, slot = i % 36u;
    if (slot < 32u) {
        packed[i] = words[tile * 32u + slot];
    } else {
        const uint group = tile * 4u + slot - 32u;
        packed[i] = uint(scales[group]) | (uint(biases[group]) << 16);
    }
}

kernel void gate(device const uint *packed [[buffer(0)]],
                 device const float *x [[buffer(3)]],
                 device float *y [[buffer(4)]], constant uint &first [[buffer(5)]],
                 uint pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = pos / 32u;
    const uint expert = ((first + row / 512u) * 73u + 19u) % 256u;
    const uint matrixRow = expert * 512u + row % 512u;
    float sum = 0.f;
    for (uint word = lane; word < 256u; word += 32u) {
        const uint tile = (matrixRow * 8u + word / 32u) * 36u;
        const uint codes = packed[tile + lane];
#if EVON_BROADCAST
        const uint local = lane < 4u ? packed[tile + 32u + lane] : 0u;
        const uint metadata = simd_shuffle(local, lane / 8u);
#else
        const uint metadata = packed[tile + 32u + lane / 8u];
#endif
        const float scale = as_type<float>(metadata << 16);
        const float bias = as_type<float>(metadata & 0xffff0000u);
        for (uint k = 0; k < 8; ++k) sum += x[word * 8 + k] * (scale * float((codes >> (k * 4)) & 15u) + bias);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}
