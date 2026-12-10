"""Bind the M2 Max FP32 SIMD-group tile directly to four independent slot buffers."""

from pathlib import Path


def direct_shader(shader, template):
    """Keep the production reduction intact and resolve private addresses once per row."""
    body = shader.read_text()
    start = body.index("inline void mk_q4_g64_prefill_64x32_bk64_f16f32_core(")
    core = body[start : body.index("\n}\n", start) + 2]
    replacements = {
        "mk_q4_g64_prefill_64x32_bk64_f16f32_core": "evon_m2_private_q4_tile",
        "device const float *X, uint xs, device float *Y, uint ys,": "device const float *X0, device const float *X1, device const float *X2, device const float *X3,\n"
        "    device float *Y0, device float *Y1, device float *Y2, device float *Y3, uint4 ends,",
        "xa[i] = X + ulong(min(y_row + simd * 32u + 8u * i + sm, M - 1u)) * xs + sn;": """{
            uint t = min(y_row + simd * 32u + 8u * i + sm, M - 1u);
            xa[i] = (t < ends.x ? X0 + ulong(t) * K :
                     t < ends.y ? X1 + ulong(t - ends.x) * K :
                     t < ends.z ? X2 + ulong(t - ends.y) * K :
                                  X3 + ulong(t - ends.z) * K) + sn;
        }""",
        "device float *yr = Y + ulong(t) * ys;": """device float *yr = t < ends.x ? Y0 + ulong(t) * N :
                           t < ends.y ? Y1 + ulong(t - ends.x) * N :
                           t < ends.z ? Y2 + ulong(t - ends.y) * N :
                                        Y3 + ulong(t - ends.z) * N;""",
    }
    for source, target in replacements.items():
        if core.count(source) != 1:
            raise ValueError("Production Q4 tile address binding changed")
        core = core.replace(source, target)
    shader.write_text(body + "\n" + core + "\n" + Path(template).read_text())
