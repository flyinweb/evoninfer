"""Apply one isolated M2 Max specialization to the pinned Qwen4 Metal source."""

from pathlib import Path

GATE = "kernel void mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32("
PACK = "inline void m1_unpack_u32_f4("


def specialize(source, variant, directory: Path):
    """Keep the generic entry point and specialize only the M2 Max build."""
    entry = PACK if variant == "packed" else GATE
    if source.count(entry) != 1:
        raise ValueError("The pinned Metal entry point changed")
    start = source.index(entry)
    body = source.index("{", start) + 1
    end = source.index("\n}\n", body)
    original = source[body:end]
    if variant == "packed":
        tuned = "\n    evon_m2_packed_q4(dst, w, sc, bi);"
    elif variant == "half":
        tuned = original
        # Accumulators, device activations, affine values and SwiGLU stay FP32.
        # Only the tile in shared memory and matrix input fragments become FP16.
        replacements = (
            ("threadgroup float Ws[", "threadgroup half Ws[", 1),
            ("threadgroup const float *wg", "threadgroup const half *wg", 2),
            (
                "m1_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>",
                "evon_m2_half_q4(reinterpret_cast<threadgroup half4 *>",
                3,
            ),
            ("simdgroup_float8x8 A0,", "simdgroup_half8x8 A0,", 4),
            ("= av.x;", "= half(av.x);", 6),
            ("= av.y;", "= half(av.y);", 6),
        )
        for old, new, expected in replacements:
            if tuned.count(old) != expected:
                raise ValueError(f"The reference gate changed at {old}")
            tuned = tuned.replace(old, new)
    else:
        raise ValueError("Unknown M2 Max tile specialization")
    helper = (directory / f"m2max_{variant}_q4.metal").read_text()
    return (
        source[:start]
        + "#ifdef EVONINFER_QWEN4_M2MAX\n"
        + helper
        + "\n#endif\n"
        + source[start:body]
        + "\n#ifdef EVONINFER_QWEN4_M2MAX\n"
        + tuned
        + "\n#else"
        + original
        + "\n#endif"
        + source[end:]
    )
