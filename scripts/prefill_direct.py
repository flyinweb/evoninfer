"""Generate isolated aligned FP32-input variants of the pinned Metal kernel."""

DIRECT_LOAD = """
                simdgroup_float8x8 input_tile;
                const uint row = r1 + 16*(sgitg/2) + 8*i;
                const device float * base = (const device float *)src1;
                simdgroup_load(input_tile, base + row*args.ne00 + loop_k + ik*8,
                               args.ne00, 0, false);
                mb[i].thread_elements()[0] = half(input_tile.thread_elements()[0]);
                mb[i].thread_elements()[1] = half(input_tile.thread_elements()[1]);"""


def variants(source):
    """Keep both cross-SIMD barriers. Restrict edits to the dense kernel."""
    start = source.index("kernel void kernel_mul_mm(")
    end = source.index("if (!FC_mul_mm_bc_out", start)
    head, body, tail = source[:start], source[start:end], source[end:]
    fence = "simdgroup_barrier(mem_flags::mem_none);"
    load = "simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);"
    if body.count(fence) != 3 or body.count(load) != 1:
        raise ValueError("Unknown dense kernel")
    scheduled = body.replace(fence, "")
    begin = scheduled.index("if (FC_mul_mm_bc_inp) {")
    stop = scheduled.index("il = (il + 2", begin)
    direct = scheduled[:begin] + scheduled[stop:]
    direct = direct.replace(load, DIRECT_LOAD)
    direct = direct.replace("lsmb += 4*64;", "")
    return head + scheduled + tail, head + direct + tail
