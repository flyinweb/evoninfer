"""AX-03. Recompute the register-kernel screen and both contention limits."""

import json
import math
import sys
from pathlib import Path

from build_paged_reader import SOURCE_SHA256
from check_agent_32k import require
from measure_shared_kv import SIZES, grade
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def regrade(data, receipt):
    """Reject slow reference tails even if every candidate timing is lower."""
    measured = grade(data["lines"], registers=True)
    require(
        data["host"] == receipt["hardware"]
        and data["host"]["chip"] == "Apple M2 Max"
        and data["host"]["gpu_cores"] == 38
        and data["returncode"] == 0
        and measured == data["report"]
        and data["reference"] != data["candidate"],
        "Bad comparison or totals",
    )
    fractions = receipt["command_cpu"]["host_busy_fraction"]
    require(
        type(fractions) in (int, float)
        and math.isfinite(fractions)
        and 0 <= fractions <= 1,
        "Missing or invalid host CPU observation",
    )
    spread = {}
    for size in SIZES:
        times = [
            float(parts[3])
            for line in data["lines"]
            if (parts := line.split())[0] == str(size)
            and int(parts[1]) >= 3
            and parts[2] == "1"
        ]
        spread[str(size)] = max(times) / min(times)
    stable = fractions <= 0.60 and max(spread.values()) <= 1.20
    return dict(
        shapes=measured["shapes"],
        host_busy_fraction=fractions,
        control_max_over_min=spread,
        eligible_for_model_trial=measured["eligible"] if stable else [],
        product_qualified=False,
    )


def audit(path):
    """Bind the intervals to the frozen baseline, source and timing method."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    record = load(path / "receipt.json")
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-contract-kv-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_shared_kv.py",
            "{output}",
            "--registers",
        ]
        and all(
            record["inputs_sha256"][key] == sha(ROOT / plan["inputs"][key])
            for key in ("runner", "probe", "source", "geometry", "reader")
        )
        and record["inputs_sha256"]["archive"] == SOURCE_SHA256,
        "Wrong command or source",
    )
    return regrade(load(path / "cases.json"), record)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
