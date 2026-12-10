// Each SIMD group reads the selected K/V row in aligned four-float lanes.
// Keep the ordered per-stripe online softmax identical to the staged reduction.
kernel void mk_qsa_attn_sparse_direct(device const float *qsa_q [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                                       device const float *v_cache [[buffer(2)]], device float *partials [[buffer(3)]],
                                       device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint S = p.taps;
    const uint r = tgid / (p.kv_heads * S);
    const uint rem = tgid % (p.kv_heads * S);
    const uint kvh = rem / S;
    const uint stripe = rem % S;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h = kvh * 8u + simd;

    const uint n_complete = (position + 1u) / p.every;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * p.every;
    const uint total_toks = n_sel * p.every + (position + 1u - partial_start);
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const device float4 *qp4 = reinterpret_cast<const device float4 *>(qsa_q + ulong(r) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0 = qp4[lane] * p.scale;
    const float4 q1 = qp4[lane + 32u] * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    for (uint idx = stripe; idx < total_toks; idx += S) {
        const uint t = (idx < n_sel * p.every) ? (sel_row[idx / p.every] * p.every + (idx % p.every))
                                               : (partial_start + (idx - n_sel * p.every));
        const ulong base = ulong(t % p.capacity) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
        const device float4 *kt4 = reinterpret_cast<const device float4 *>(k_cache + base);
        const device float4 *vt4 = reinterpret_cast<const device float4 *>(v_cache + base);
        const float dot_v = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
        const float nm = max(m, dot_v);
        const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
        const float es = metal::precise::exp(dot_v - nm);
        m = nm;
        l = l * f + es;
        o0 = o0 * f + es * vt4[lane];
        o1 = o1 * f + es * vt4[lane + 32u];
    }

    device float *dst = partials + ((ulong(r) * p.heads + h) * S + stripe) * 260u;
    reinterpret_cast<device float4 *>(dst)[lane] = o0;
    reinterpret_cast<device float4 *>(dst)[lane + 32u] = o1;
    if (lane == 0u) {
        dst[256] = m;
        dst[257] = l;
    }
}
