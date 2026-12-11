"""Check two pending Metal command buffers and independent context teardown on the reference Mac."""

import ctypes as ct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from desktop_download import digest


def bridge(directory, output):
    """Build the same Objective-C and C++ bridge used by the native Qwen worker."""
    pages = output.with_suffix(".o")
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-std=c++17",
            "-O2",
            "-c",
            directory / "prefix_pages.cpp",
            "-o",
            pages,
        ],
        check=True,
    )
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-dynamiclib",
            "-O2",
            "-fblocks",
            directory / "metal.m",
            pages,
            "-lc++",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "IOKit",
            "-o",
            output,
        ],
        check=True,
    )
    return output


def exercise(path):
    """Keep one command unretired while a different host thread opens and closes its queue."""
    lib = ct.CDLL(str(path))
    addr, size = ct.c_void_p, ct.c_size_t
    for name, result, params in (
        ("fm_open", addr, [ct.c_char_p]),
        ("fm_close", None, [addr]),
        ("fm_alloc", addr, [addr, size]),
        ("fm_release", None, [addr]),
        ("fm_contents", addr, [addr]),
        ("fm_blit_copy", ct.c_int, [addr, addr, size, addr, size, size]),
        ("fm_d2_commit", ct.c_int, [addr]),
        ("fm_d2_drain", ct.c_int, [addr, size]),
        ("fm_d2_pending_count", size, [addr]),
        ("fm_error", ct.c_char_p, []),
        ("fm_finish", ct.c_int, [addr]),
    ):
        func = getattr(lib, name)
        func.argtypes, func.restype = params, result

    def open_queue(cleanup, word):
        ctx = lib.fm_open(
            b"#include <metal_stdlib>\nusing namespace metal;\nkernel void witness(){}"
        )
        if not ctx:
            raise ValueError("Could not open a Metal queue")
        cleanup.callback(lib.fm_close, ctx)
        buffers = []
        for _ in range(2):
            buf = lib.fm_alloc(ctx, 4)
            if not buf:
                raise ValueError("Could not allocate a blit witness")
            buffers.append(buf)
            cleanup.callback(lib.fm_release, buf)
        src, dst = buffers
        ct.c_uint32.from_address(lib.fm_contents(src)).value = word
        ct.c_uint32.from_address(lib.fm_contents(dst)).value = 0
        if not lib.fm_blit_copy(ctx, src, 0, dst, 0, 4):
            raise ValueError("Could not enqueue the independent blit")
        committed = bool(lib.fm_d2_commit(ctx))
        row = dict(
            submitted=committed,
            error=None if committed else lib.fm_error().decode(),
            outstanding=lib.fm_d2_pending_count(ctx),
        )
        return ctx, dst, row

    def retire(queue):
        ctx, dst, row = queue
        # Complete an old bridge's unsubmitted command on its own thread as well.
        if not lib.fm_d2_drain(ctx, 0) or not lib.fm_finish(ctx):
            raise ValueError("Could not retire private work")
        row.update(
            retired=lib.fm_d2_pending_count(ctx),
            word=ct.c_uint32.from_address(lib.fm_contents(dst)).value,
        )

    with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second:
        a, b = ExitStack(), ExitStack()
        try:
            one = first.submit(open_queue, a, 0x13579).result()
            two = second.submit(open_queue, b, 0x2468A).result()
            second.submit(retire, two).result()
            second.submit(b.close).result()
            survivor = first.submit(lib.fm_d2_pending_count, one[0]).result()
            first.submit(retire, one).result()
            return dict(
                bridge_sha256=digest(path),
                first=one[2],
                second=two[2],
                after_other_close=survivor,
            )
        finally:
            second.submit(b.close).result()
            first.submit(a.close).result()
