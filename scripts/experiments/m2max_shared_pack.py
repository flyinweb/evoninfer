"""Re-layout only the weight and metadata reads in the production Q4 tile."""


def specialize(core):
    """Keep unpacking, shared storage, FP32 matrix instructions and stores identical."""
    start = core.index("    const uint r0 = lid >> 1u")
    end = core.index("    {\n        threadgroup float4 *d", start)
    body = (
        core[:start]
        + """    const uint r0 = lid >> 1u, c_off = (lid & 1u) * 16u;
    const device uint *tile = reinterpret_cast<device const uint *>(wb) + (y_col / 32u) * (2048u / 64u) * 288u;
    uint2 cw0 = reinterpret_cast<device const uint2 *>(tile)[lid];
    uint2 cw1 = reinterpret_cast<device const uint2 *>(tile + 128u)[lid];
    uint metadata = tile[256u + r0];
    float sc = as_type<float>(metadata << 16u), bi = as_type<float>(metadata & 0xffff0000u);
"""
        + core[end:]
    )
    start = body.index("                cw0 = wp0[")
    end = body.index("\n            }", start)
    body = (
        body[:start]
        + """                tile += 288u;
                cw0 = reinterpret_cast<device const uint2 *>(tile)[lid];
                cw1 = reinterpret_cast<device const uint2 *>(tile + 128u)[lid];
                metadata = tile[256u + r0];
                sc = as_type<float>(metadata << 16u);
                bi = as_type<float>(metadata & 0xffff0000u);"""
        + body[end:]
    )
    return body.replace(
        "mk_q4_g64_prefill_64x32_bk64_f16f32_core(", "evon_packed_q4_core(", 1
    )
