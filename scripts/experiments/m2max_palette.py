"""Replace just the affine Q4 weight load with an immutable per-matrix palette."""


def specialize(core):
    """Use original packed nibbles and a 16-entry FP32 table per distinct BF16 pair."""
    lo = core.index("    const device ushort *sb0")
    hi = core.index("    {\n        threadgroup float4 *d", lo)
    core = (
        core[:lo]
        + """    const device ushort *ids = reinterpret_cast<device const ushort *>(sb + so) + ulong(o0) * (K / 64u);
    const device float *tables = reinterpret_cast<device const float *>(bb + bo);
    uint2 cw0 = wp0[0], cw1 = wp0[2];
    const device float *palette = tables + 16u * ids[0];
"""
        + core[hi:]
    )
    lo = core.index("                const float v = as_type<float>(uint(sb0[")
    hi = core.index("\n            }", lo)
    core = (
        core[:lo]
        + "                palette = tables + 16u * ids[(k0 + 64u) / 64u];"
        + core[hi:]
    )
    if core.count("m1_unpack_u32_f4(") != 6:
        raise ValueError("Production nibble reads changed")
    return """inline void evon_palette_unpack(threadgroup float4 *dst, uint word, device const float *table) {
    dst[0] = float4(table[word & 15u], table[(word >> 4u) & 15u],
                    table[(word >> 8u) & 15u], table[(word >> 12u) & 15u]);
    dst[1] = float4(table[(word >> 16u) & 15u], table[(word >> 20u) & 15u],
                    table[(word >> 24u) & 15u], table[word >> 28u]);
}
""" + core.replace(
        "mk_q4_g64_prefill_64x32_bk64_f16f32_core(", "evon_palette_core(", 1
    ).replace("m1_unpack_u32_f4(", "evon_palette_unpack(").replace(
        ", sc, bi);", ", palette);"
    )
