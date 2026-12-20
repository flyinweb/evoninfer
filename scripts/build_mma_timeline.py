"""AX-03. Build an isolated diagnostic module. Never ship timing hooks."""

from unittest.mock import patch

import build_frozen_mma as build

FOLDER = build.ROOT / ".build/release08/timeline/llama"
OVERLAY = build.OVERLAY / "thin-spans.patch"


def instrument(source):
    """Capture uptime just before registering completion, not a GPU enqueue time."""
    changes = [
        ("+#include <fcntl.h>", "+#include <fcntl.h>\n+#include <time.h>"),
        (
            "+    const int total = gf->n_nodes;",
            "+    const int total = gf->n_nodes;\n"
            "+    const uint64_t ready = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);",
        ),
        (
            "MTLCommandBufferStatusCompleted,",
            "MTLCommandBufferStatusCompleted, ready,",
        ),
        ("+24,59", "+24,61"),
        ("+551,7", "+553,7"),
        ("+647,7", "+649,7"),
        ("+880,7", "+882,7"),
    ]
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError("Unexpected Metal clock overlay")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    work = build.ROOT / ".build/reader"
    base = build.guarded_overlay
    timing = instrument(OVERLAY.read_text())
    with patch.object(
        build, "guarded_overlay", lambda path: base(path) + timing
    ):
        build.stage_reader(work, work / "libexec/llama", FOLDER)
