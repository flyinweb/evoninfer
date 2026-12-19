"""Check AX-03 balanced routed projection probes without assigning mixed time."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from check_agent_32k import require, validate_arm, validate_case
from check_mac16_spans import decode, duration, summarize
from perf_journal import load, read_receipt, sha


def batches(rows, kind):
    """Require exactly twelve full batches and complementary split positions."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.graph].append(row)
    result = []
    for key in sorted(groups):
        group = groups[key]
        if max(r.tokens for r in group) != 2048:
            continue
        selected = [r for r in group if r.tokens == 2048]
        pure = [r for r in selected if r.routed == r.end - r.first]
        n = len(result)
        split = (n % 4 in (1, 2)) != (kind == "code")
        require(sum(r.routed for r in selected) == 117, "Missing routed work")
        require(
            (len(pure) == len(selected)) if split else not pure,
            "Wrong split position",
        )
        start = min(r.start_ns for r in group)
        end = max(r.end_ns for r in group)
        union = duration(group)
        require(
            abs(union - sum(r.end_ns - r.start_ns for r in group) / 1e9) < 1e-6,
            "Overlapping buffers",
        )
        result.append(
            dict(
                position=n + 1,
                split=split,
                commands=len(group),
                envelope_s=(end - start) / 1e9,
                union_s=union,
                routed_s=duration(pure) if split else None,
            )
        )
    require(len(result) == 12, "Missing full prompt batches")
    return result


def analyze(case):
    """Include gaps when checking perturbation and use a conservative time share."""
    stats = validate_case(case)
    first = case["calls"][0]
    require(first["cached"] == 0, "Expected cold prompt")
    rows = decode(case)
    coverage = summarize(
        rows, first["prompt"], first["prefill_s"], first["output"]
    )
    samples = batches(rows, case["kind"])
    split = sum(s["envelope_s"] for s in samples if s["split"])
    base = sum(s["envelope_s"] for s in samples if not s["split"])
    routed = sum(s["routed_s"] or 0 for s in samples)
    return dict(
        wall_s=stats["wall_s"],
        prefill_s=first["prefill_s"],
        coverage=coverage,
        samples=samples,
        envelope_delta=split / base - 1,
        routed_share=routed / split,
    )


def check(attempt):
    """Only use the isolated module and source inputs in this study."""
    plan = attempt.parents[1] / "plan.json"
    status, _ = read_receipt(attempt, load(plan), sha(plan))
    require(status == "complete", "Incomplete attempt")
    receipt = load(attempt / "receipt.json")
    data = load(attempt / "cases.json")
    arm = data["arm"]
    active = arm["startup"]["active"]
    require(
        data["host"] == receipt["hardware"]
        and arm["module_sha256"] == receipt["inputs_sha256"]["module"]
        and arm["tier"] == 16
        and active["prompt_microbatch"] == 2048
        and active["compact_prefill"]
        and active["ple_cache_mib"] == 64
        and active["recurrent_checkpoints"] == 2,
        "Reader changed",
    )
    tasks = {c["kind"]: analyze(c) for c in validate_arm(arm, data["host"])}
    return dict(
        tasks=tasks,
        prioritize_routed=all(
            abs(t["envelope_delta"]) <= 0.05 and t["routed_share"] >= 0.5
            for t in tasks.values()
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    print(
        json.dumps(
            check(parser.parse_args().attempt), indent=2, allow_nan=False
        )
    )
