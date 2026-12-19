"""Regrade the cold 32K dense Metal trial, requiring paired zero-hit prompts."""

import json
import math
import sys
from pathlib import Path

from check_agent_32k import require, validate_arm, validate_case
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def audit(path):
    """Report end-to-end timing independently of the prefill reduction."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    host = data["host"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-dense-tiles-v1"
        and host == receipt["hardware"]
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30,
        "Incomplete or mismatched hardware record",
    )
    for name in (
        "grade",
        "agent_32k_cases.py",
        "patch",
        "gpu_test",
        "test_driver",
    ):
        require(
            inputs[name] == sha(ROOT / plan["inputs"][name]),
            "Changed input: " + name,
        )
    require(
        inputs["module"] != inputs["libggml-metal.so"], "Identical Metal images"
    )
    ab = plan["command"][-1]
    require(ab in ("ab", "ba"), "Missing order")
    variants = ("base", "dense") if ab == "ab" else ("dense", "base")
    rows = {}
    for arm, variant in zip(data["arms"], variants, strict=True):
        key = "libggml-metal.so" if variant == "base" else "module"
        require(
            arm["variant"] == variant
            and arm["tier"] == 16
            and arm["control"] is (variant == "base")
            and arm["module_sha256"] == inputs[key]
            and arm["width"] == 2048
            and arm["startup"]["active"]["prompt_microbatch"] == 2048,
            "Mismatched variant",
        )
        jobs = {}
        for case in validate_arm(arm, host):
            row = validate_case(case)
            first = case["calls"][0]
            prefill = first["prefill_s"]
            require(
                first["cached"] == 0
                and math.isfinite(prefill)
                and 0 < prefill <= row["first_s"],
                "Warm or invalid timing",
            )
            jobs[case["kind"]] = dict(
                row,
                prompt=first["prompt"],
                cold_s=prefill,
                tok_s=row["tokens"] / row["wall_s"],
            )
        rows[variant] = dict(jobs=jobs, peak_bytes=arm["guard"]["peak_bytes"])
    return dict(
        arms=rows, **compare(rows["base"]["jobs"], rows["dense"]["jobs"])
    )


def compare(base, candidate):
    """Apply the precommitted screening rule without rounding."""
    require(
        set(base) == set(candidate) == {"agent", "code"}
        and all(a["prompt"] == candidate[k]["prompt"] for k, a in base.items()),
        "Mismatched tasks or token counts",
    )

    def total(jobs, metric):
        return sum(row[metric] for row in jobs.values())

    savings = 1 - total(candidate, "cold_s") / total(base, "cold_s")
    wall = 1 - total(candidate, "wall_s") / total(base, "wall_s")
    return dict(
        pooled_prefill_reduction=savings,
        pooled_wall_reduction=wall,
        advance_to_reverse_order=savings >= 0.03
        and wall > 0
        and all(candidate[k]["cold_s"] < v["cold_s"] for k, v in base.items()),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
