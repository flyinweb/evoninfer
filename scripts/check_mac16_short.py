"""Replay the 1K short action without granting credit for incomplete work."""

import json
import sys
from pathlib import Path

from agent_32k_cases import KINDS
from check_agent_32k import require
from check_stable_mac16 import validate_primer
from measure_mac16_short import drive
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def grade(case):
    """Bind a live dry-run result to its input, stream, arguments and exact operation."""
    rows = case["calls"]
    require(
        len(rows) == 3 and case["passed"] is True and "error" not in case,
        "Incomplete task",
    )
    it = iter(rows)
    observed = drive(case["kind"], lambda step, body: next(it))
    require(observed == case["observation"], "Unverified local result")
    seed, receipt, row = rows
    wall = sum(r["wall_s"] for r in rows)
    return dict(
        first_s=seed["wall_s"],
        receipt_s=receipt["wall_s"],
        receipt_cached=receipt["cached"],
        action_s=row["wall_s"],
        action_cached=row["cached"],
        new_input=row["prompt"] - row["cached"],
        output=row["output"],
        prefill_s=row["prefill_s"],
        decode_s=row["decode_s"],
        first_visible_s=row["first_visible_s"],
        output_per_s=row["output"] / row["wall_s"],
        deadline_s=row["output"] / 30,
        wall_s=wall,
        cold_inclusive_output_per_s=sum(r["output"] for r in rows) / wall,
        passed_rate=row["output"] / row["wall_s"] > 30,
    )


def audit(path):
    """Compare every case to the matching stock process configuration."""
    parent = path.parent.parent
    plan = read_plan(parent)
    status, digest = read_receipt(path, plan, sha(parent / "plan.json"))
    record = load(path / "receipt.json")
    data = load(path / "cases.json")
    inputs = record["inputs_sha256"]
    ref = ROOT / plan["inputs"]["stock_cases"]
    original = load(ref.with_name("receipt.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-short-action-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_mac16_short.py",
            "{output}",
        ]
        and all(inputs[k] == v for k, v in original["inputs_sha256"].items())
        and all(
            sha(ROOT / plan["inputs"][k]) == inputs[k]
            for k in (
                "short",
                "short_grade",
                "short_driver",
                "stock_cases",
                "stock_receipt",
                "driver",
                "runner",
                "merge",
                "delta",
                "stable_grade",
                "agent_32k_cases.py",
            )
        )
        and original["case_sha256"] == inputs["stock_cases"]
        and data["host"] == record["hardware"] == original["hardware"]
        and data["simulated_ram"] is True
        and data["variant"] == "stock"
        and "error" not in data
        and data["startup"]["status"] == "pass"
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["active"] == load(ref)["startup"]["active"]
        and data["pack_sha256"] == inputs["pack"]
        and data["metal_sha256"] == inputs["libggml-metal.so"]
        and not data["guard"]["blocked"]
        and 0
        < data["guard"]["peak_bytes"]
        <= data["guard"]["limit_bytes"]
        == 12 << 30
        and [c["kind"] for c in data["cold"]] == list(KINDS),
        "Invalid short trial",
    )
    validate_primer(data)
    tasks = {c["kind"]: grade(c) for c in data["cold"]}
    return dict(
        tasks=tasks,
        peak_bytes=data["guard"]["peak_bytes"],
        host_busy=record["command_cpu"]["host_busy_fraction"],
        all_above_30=all(t["passed_rate"] for t in tasks.values()),
        product_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
