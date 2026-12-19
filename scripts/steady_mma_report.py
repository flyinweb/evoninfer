"""AX-03. Decide the next profiling target from four verified zero-hit histories."""

import json
import math
import statistics
import sys
from pathlib import Path

from check_agent_32k import require
from check_mma_timeline import CONTROL, audit
from measure_short_admission import SAMPLES, SECONDS, allowed
from perf_journal import load, sha
from qualify_frozen_mma import trace_comparison

TASKS = ("cold_agent", "cold_code", "warm_agent", "warm_code")


def summarize(traces):
    """No pooling across tasks, partial chunks or exposure of the same wait twice."""
    require(set(traces) == set(TASKS), "Four prompt histories required")
    result = {}
    for name in TASKS:
        trace = traces[name]
        full = [
            seconds
            for width, seconds in zip(
                trace["batches"], trace["batch_gpu_s"], strict=True
            )
            if width == 2048
        ]
        require(
            len(full) >= 8 and all(math.isfinite(t) and t > 0 for t in full),
            "Need two disjoint sets of four full batches",
        )
        early = statistics.median(full[:4])
        late = statistics.median(full[-4:])
        io = trace["request_io"]
        result[name] = {
            "first_four_median_s": early,
            "last_four_median_s": late,
            "late_over_early": late / early,
            "full_batches": len(full),
            "gpu_share": trace["gpu_share"],
            "ready_outside_gpu_s": trace["exposed_ready_s"],
            "read_bytes": io["read_bytes"],
            "pageins": io["pageins"],
        }
    return result


def decide(path):
    """Require the exact preflight, command buffers and typed response streams."""
    study = path.parent.parent
    receipt = load(path / "receipt.json")
    preflight = study / "preflight.json"
    require(
        sha(preflight) == receipt["inputs_sha256"]["preflight"],
        "Changed preflight",
    )
    rows = load(preflight)
    require(
        len(rows) == SAMPLES and all(allowed(row, SECONDS) for row in rows),
        "Incomplete preflight",
    )
    detail = audit(path)
    comparison = trace_comparison(
        load(CONTROL / "cases.json"), load(path / "cases.json")
    )
    accepted = detail["matching_guarded"] and not any(comparison.values())
    histories = summarize(detail["traces"])
    return dict(
        accepted_diagnostic=accepted,
        product_qualified=False,
        prioritize_device_profiling=accepted
        and all(
            t["gpu_share"] >= 0.95 and t["read_bytes"] == 0
            for t in histories.values()
        ),
        histories=histories,
        comparison=comparison,
        detail=detail,
    )


if __name__ == "__main__":
    print(json.dumps(decide(Path(sys.argv[1])), indent=2, allow_nan=False))
