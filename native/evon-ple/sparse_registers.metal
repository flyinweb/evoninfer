// AX-03 diagnostic only. FP16 K/V, FP32 Q, one sequence and one mask,
// exactly 16 query heads and two KV heads. No bias, sinks or softcap.
// Insert after the embedded GGML argument definitions.
template<ushort Stripe>
kernel void evon_sparse_registers(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * queries,
        device const char * keys,
        device const char * values,
        device const char * mask,
        device const char * unused_sinks,
        device const char * unused_pad,
        device float4 * output,
        device const int * indices,
        threadgroup float * work [[threadgroup(0)]],
        uint3 pos [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort group [[simdgroup_index_in_threadgroup]]) {
    const uint row = pos.x;
    const uint head = pos.y;
    const device float4 * q = (device const float4 *)
        (queries + row*args.nb01 + head*args.nb02);
    // Match GGML's half query staging and two dot products per lane.
    const float4 q0 = float4(half4(q[lane]));
    const float4 q1 = float4(half4(q[lane + 32]));
    keys += (head/8)*args.nb12;
    values += (head/8)*args.nb22;
    const device half * bias = (device const half *)(mask + row*args.nb31);
    indices += row*args.n_kv_max_padded;

    threadgroup float4 * partial = (threadgroup float4 *)(work + 8) + group*64;
    float maximum = -FLT_MAX/2;
    float total = 0;
    float4 out0 = 0, out1 = 0;
    for (int begin = group*32; begin < args.ne11; begin += 128) {
        const int index = indices[begin + lane];
        const half weight = index >= 0 ? bias[index] : -MAXHALF;
        if (simd_max(weight) <= -MAXHALF) {
            continue;
        }
        float score = 0;
        for (ushort start = 0; start < 32; start += Stripe) {
            FOR_UNROLL (ushort offset = 0; offset < Stripe; ++offset) {
                const ushort j = start + offset;
                const int id = simd_shuffle(index, j);
                if (id >= 0) {
                    const device half4 * k = (device const half4 *)(keys + id*args.nb11);
                    float sum = dot(float4(k[lane]), q0);
                    sum += dot(float4(k[lane + 32]), q1);
                    sum = simd_sum(sum);
                    if (lane == j) { score = sum; }
                }
            }
        }
        const float s = fma(score, args.scale, float(weight));
        const float prior = maximum;
        maximum = simd_max(max(maximum, s));
        const float normalizer = exp(prior - maximum);
        const float probability = exp(s - maximum);
        total = total*normalizer + simd_sum(probability);
        // Preserve the original FP32 rounding before the value update.
        partial[lane] = out0*normalizer;
        partial[lane + 32] = out1*normalizer;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 v0 = 0, v1 = 0;
        for (ushort start = 0; start < 32; start += Stripe) {
            FOR_UNROLL (ushort offset = 0; offset < Stripe; ++offset) {
                const ushort j = start + offset;
                const int id = simd_shuffle(index, j);
                if (id >= 0) {
                    const device half4 * v = (device const half4 *)(values + id*args.nb21);
                    const float p = simd_shuffle(probability, j);
                    v0 += float4(v[lane])*p;
                    v1 += float4(v[lane + 32])*p;
                }
            }
        }
        out0 = partial[lane] + v0;
        out1 = partial[lane+32] + v1;
    }

    // Reuse the scaled output buffer for cross-SIMD reductions. The four
    // partial results must merge in the original 0+2, 1+3, 0+1 order.
    partial[lane] = out0;
    partial[lane + 32] = out1;
    if (lane == 0) {
        work[2*group] = total;
        work[2*group + 1] = maximum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort step = 2; step > 0; step >>= 1) {
        if (group < step) {
            const float other = work[2*(group + step) + 1];
            const float merged = max(maximum, other);
            const float a = exp(maximum - merged);
            const float b = exp(other - merged);
            total = total*a + work[2*(group + step)]*b;
            maximum = merged;
            if (lane == 0) {
                work[2*group] = total;
                work[2*group + 1] = maximum;
            }
            out0 = partial[lane]*a + partial[lane + step*64]*b;
            out1 = partial[lane + 32]*a + partial[lane + 32 + step*64]*b;
            partial[lane] = out0;
            partial[lane + 32] = out1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (group == 0) {
        const float scale = total == 0 ? 0 : 1.0f/total;
        const uint dst = (row*16 + head)*64 + lane;
        output[dst] = out0*scale;
        output[dst+32] = out1*scale;
    }
}

typedef decltype(evon_sparse_registers<2>) evon_sparse_t;
template [[host_name("evon_sparse_2")]] kernel evon_sparse_t evon_sparse_registers<2>;
template [[host_name("evon_sparse_4")]] kernel evon_sparse_t evon_sparse_registers<4>;
