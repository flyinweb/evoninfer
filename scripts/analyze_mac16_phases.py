"""Reconcile frozen 32K Agent and Code API clocks without rerunning inference."""

import argparse
import math
from pathlib import Path

from agent_32k_cases import KINDS
from check_agent_32k import require, validate_case
from perf_journal import ROOT, STUDIES, load, read_receipt, save, sha

STUDY = ROOT / STUDIES / "mac16-phase-budget"
ARMS = ("mixed-control", "mixed-expert", "tool-guidance", "expert-guidance")
TARGET = 30


def cold_budget(cold, other, prompt, output):
    """Bound initial prefill at fixed non-cold costs and observed output length."""
    deadline = output / TARGET
    remaining = deadline - other
    return {
        "target_wall_s": deadline,
        "cold_budget_s": remaining,
        "required_cold_speedup": cold / remaining if remaining > 0 else None,
        "required_input_tok_s": prompt / remaining if remaining > 0 else None,
    }


def reconcile(call):
    """Keep the unassigned interval distinct from nested server counters."""
    prefill, decode = call["prefill_s"], call["decode_s"]
    require(
        all(
            type(t) in (int, float) and math.isfinite(t) and t > 0
            for t in (prefill, decode, call["wall_s"])
        ),
        "Missing or invalid phase timing",
    )
    residual = call["wall_s"] - (prefill + decode)
    require(residual >= 0, "Server clocks exceed client wall time")
    return residual


def analyze(case):
    """Regrade task outcomes before budgeting the three measured API calls."""
    stats = validate_case(case)
    calls = case["calls"]
    first = calls[0]
    require(
        first["cached"] == 0 and all(c["cached"] > 0 for c in calls[1:]),
        "Expected cold action and two reused histories",
    )
    residuals = [reconcile(c) for c in calls]
    cold = first["prefill_s"]
    wall = stats["wall_s"]
    budget = cold_budget(cold, wall - cold, first["prompt"], stats["tokens"])
    return {
        "task": case["kind"],
        "first_input_sha256": first["input_sha256"],
        "first_prompt": first["prompt"],
        **stats,
        "initial_prefill_s": cold,
        "initial_share": cold / wall,
        "later_prefills_s": [c["prefill_s"] for c in calls[1:]],
        "decode_s": [c["decode_s"] for c in calls],
        "unassigned_s": residuals,
        **budget,
        "prioritize_cold_trace": cold / wall > 0.9
        and cold > budget["target_wall_s"],
    }


def reviewed_arm(inputs, arm):
    """Bind original cases to their reviewed receipt, hardware and active limits."""
    path = ROOT / inputs[arm]
    plan = ROOT / inputs[arm + "-plan"]
    review = load(ROOT / inputs[arm + "-review"])
    receipt = ROOT / inputs[arm + "-receipt"]
    status, _ = read_receipt(path.parent, load(plan), sha(plan))
    require(
        status == "complete"
        and receipt == path.with_name("receipt.json")
        and review["attempts"][path.parent.name] == sha(receipt)
        and review["evidence"][inputs[arm]] == sha(path),
        "Unreviewed source attempt",
    )
    data = load(path)
    host = data["host"]
    guard = data["guard"]
    active = data["startup"]["active"]
    require(
        host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and active["weights"] == "GGUF UD-IQ1_S"
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Wrong source profile",
    )
    require(tuple(c["kind"] for c in data["long"]) == KINDS, "Missing task")
    return [analyze(case) for case in data["long"]]


def report():
    """Return all individual observations with no pooled performance claim."""
    inputs = load(STUDY / "plan.json")["inputs"]
    results = {arm: reviewed_arm(inputs, arm) for arm in ARMS}
    return {
        "source": "Offline reanalysis of 96 GiB M2 Max source runs simulating 16 GiB",
        "target_output_tok_s": TARGET,
        "arms": results,
        "instrument_cold_path": all(
            row["prioritize_cold_trace"]
            for rows in results.values()
            for row in rows
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = report()
    if args.check:
        require(load(args.path) == result, "Phase report differs from source")
    else:
        save(args.path, result)
