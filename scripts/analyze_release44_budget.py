"""AX-03/12 retrospective latency accounting for the frozen cold requests."""

import json
import math

from check_080_freeze import AUDIT, STUDY
from perf_journal import load, sha
from qualify_adaptive_service import assess


def split(call, limit):
    """Hold non-prefill costs fixed. The remainder is not a measured GPU wait."""
    wall, prefill, decode = (
        call[k] for k in ("wall_s", "prefill_s", "decode_s")
    )
    if (
        not all(
            math.isfinite(t) and t > 0 for t in (wall, prefill, decode, limit)
        )
        or call["cached"] != 0
        or call["step"] != "action"
        or not call["done"]
        or call["finish"] != "tool_calls"
        or prefill + decode > wall
    ):
        raise ValueError(
            "Expected a complete uncached action with consistent clocks"
        )
    budget = limit - (wall - prefill)
    return dict(
        wall_s=wall,
        prefill_s=prefill,
        decode_s=decode,
        unattributed_s=wall - prefill - decode,
        prefill_budget_s=budget,
        required_prefill_saving_s=max(0, wall - limit),
        required_prefill_fraction=max(0, wall - limit) / prefill,
    )


def report():
    """Regrade locked inputs before decomposing the two observed service runs."""
    audit = STUDY / "audit.json"
    runs = sorted((STUDY / "attempts").iterdir())
    if sha(audit) != AUDIT or assess(runs) != load(audit):
        raise ValueError("The release audit changed")
    limit = load(audit)["cold_limit_s"]
    result = {}
    for path in runs:
        result[path.name] = {
            row["kind"]: split(row["calls"][0], limit)
            for row in load(path / "cases.json")["cold"]
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
