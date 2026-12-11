"""Build a sibling Metal entry with two exact BF16 metadata groups per load."""

CONTROL = "mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32"
CANDIDATE = "mk_evon_m2_expert_affine_pairs"


def specialize_affine_pairs(metal):
    """Keep the arithmetic core identical to the pinned sorted expert kernel."""
    entry = f"kernel void {CONTROL}("
    if metal.count(entry) != 1 or CANDIDATE in metal:
        raise ValueError("Unexpected sorted expert kernel source")
    start = metal.index(entry)
    end = metal.index("\n}\n", start) + 2
    body = metal[start:end].replace(CONTROL, CANDIDATE)
    edits = [
        (
            """    float v0 = (lir < 2u) ? m1_ld_pbf16(sbp) : 0.0f;
    float sc = simd_shuffle(v0, r_base), bi = simd_shuffle(v0, r_base + 1u);""",
            """    uint pair = lir < 2u ? *reinterpret_cast<device const uint *>(sbp) : 0u;
    uint scales = simd_shuffle(pair, r_base);
    uint biases = simd_shuffle(pair, r_base + 1u);
    float sc = as_type<float>(scales << 16u);
    float bi = as_type<float>(biases << 16u);""",
        ),
        (
            """            const float v = (lir < 2u) ? m1_ld_pbf16(sbp + ulong((k0 + 64u) >> 6u) * 2ul) : 0.0f;
            sc = simd_shuffle(v, r_base); bi = simd_shuffle(v, r_base + 1u);""",
            """            const uint group = (k0 + 64u) >> 6u;
            if ((group & 1u) == 0u) {
                pair = lir < 2u ? reinterpret_cast<device const uint *>(sbp)[group >> 1u] : 0u;
                scales = simd_shuffle(pair, r_base);
                biases = simd_shuffle(pair, r_base + 1u);
                sc = as_type<float>(scales << 16u);
                bi = as_type<float>(biases << 16u);
            } else {
                sc = as_type<float>(scales & 0xffff0000u);
                bi = as_type<float>(biases & 0xffff0000u);
            }""",
        ),
    ]
    for before, after in edits:
        if body.count(before) != 1:
            raise ValueError("The expert kernel metadata reader changed")
        body = body.replace(before, after)
    return metal + "\n#ifdef EVONINFER_QWEN4_M2MAX\n" + body + "\n#endif\n"
