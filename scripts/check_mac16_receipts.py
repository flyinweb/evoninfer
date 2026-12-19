"""Regrade automatic tool decisions, strict receipt values and negative controls offline."""

import json
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import check_mac16_edit_sweep as grading
import measure_mac16_receipts as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_mac16_checkpoints import trace
from measure_mac16_receipts import sweep
from perf_journal import ROOT, load, read_plan, read_receipt, sha

STUDY = ROOT / "docs/performance/experiments/mac16-receipts"


def abstention(row):
    """Check the raw negative response and its independent token trace."""
    body, expected = study.negative(row["kind"])
    (call,) = row["calls"]
    (record,) = row["trace"]
    trace(call, record)
    attempted = study.lines.attempted(call)
    passed = (
        not attempted and call["finish"] == "stop" and call["text"] == expected
    )
    require(
        call["input_sha256"] == fingerprint(body)
        and call["step"] == "abstain"
        and call["done"] is True
        and 27500 <= call["prompt"] <= 28672
        and call["reserve"] == 4096
        and 0 < call["output"] <= 4096
        and attempted is row["attempted"]
        and passed is row["passed"],
        "Negative control drift",
    )
    return dict(
        passed=passed, attempted=attempted, truncated=call["finish"] == "length"
    )


def grade_arm(arm, strict):
    """Keep complete jobs, cache savings and malformed outputs separate."""
    cases = arm["cases"]
    require(
        arm["strict"] is strict
        and [(r["kind"], r["phase"]) for r in cases]
        == [
            (k, p)
            for k in ("agent", "code")
            for p in ("seed", "repeat", "negative")
        ],
        "Arm drift",
    )
    result = {}
    for kind in ("agent", "code"):
        seed, repeat, negative = [r for r in cases if r["kind"] == kind]
        jobs = []
        for row in (seed, repeat):
            job = grading.replay(
                row, 0, payload=partial(study.request, strict=strict)
            )
            receipt = row["calls"][1] if len(row["calls"]) >= 2 else None
            job["receipt_cached"] = receipt["cached"] if receipt else None
            job["receipt_correct"] = len(row["calls"]) == 3
            jobs.append(job)
        result[kind] = dict(jobs=jobs, negative=abstention(negative))
    return result


def audit(path):
    """Confirm the sealed artifact, hardware, memory guard and paired requests."""
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-receipts-v1",
        "Unsealed study",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "receipts",
        "sweep",
        "lines",
        "session",
        "agent_32k_cases.py",
        "measure_agent_32k.py",
        "runner",
        "audit",
        "control_receipt",
    ):
        require(
            sha(ROOT / plan["inputs"][key]) == inputs[key], "Study input drift"
        )
    old = load(ROOT / plan["inputs"]["control_receipt"])["inputs_sha256"]
    data = load(path / "cases.json")
    host = data["host"]
    require(
        host == receipt["hardware"]
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and data["simulated_ram"] is True,
        "Host drift",
    )
    result = {}
    for arm, strict in zip(data["arms"], (False, True), strict=True):
        guard = arm["guard"]
        start = arm["startup"]
        active = start["active"]
        require(
            arm["implementation"]
            == inputs["control-" + grading.LIB]
            == old[grading.LIB]
            and all(inputs[k] == old[k] for k in ("base1", "base2"))
            and start["status"] == "pass"
            and start["hardware"] == dict(host, ram_bytes=16 << 30)
            and active["context"] == 32768
            and active["slots"] == 1
            and active["weights"] == "GGUF UD-IQ1_S"
            and not active["dflash"]
            and not guard["blocked"]
            and 0
            < guard["peak_bytes"]
            <= guard["limit_bytes"]
            == active["engine_limit_bytes"]
            == 12 << 30
            and all(
                r["memory"]["samples"] >= 2
                and 0 < r["memory"]["peak"] <= 12 << 30
                for r in arm["cases"]
            ),
            "Invalid reader or memory accounting",
        )
        with (
            patch.object(sweep, "OPERANDS", study.OPERANDS),
            patch.object(sweep, "POSITIONS", study.POSITIONS),
        ):
            result["strict" if strict else "control"] = grade_arm(arm, strict)
    retain = True
    for kind in ("agent", "code"):
        groups = [result[label][kind] for label in ("control", "strict")]
        control, candidate = groups
        require(
            [r["prompt_hash"] for r in control["jobs"]]
            == [r["prompt_hash"] for r in candidate["jobs"]],
            "Unmatched initial requests",
        )
        retain &= candidate["negative"]["passed"] and all(
            j["passed"] and not j["truncated"] and j["receipt_cached"] >= 27000
            for j in candidate["jobs"]
        )
        for label, start in (("including_seed", 0), ("continuous", 1)):
            rates = [grading.rate(g["jobs"][start:]) for g in groups]
            if any(r["tok_s"] is None for r in rates):
                for rate in rates:
                    rate["tok_s"] = None
            for group, rate in zip(groups, rates, strict=True):
                group[label] = rate
    return dict(retain=retain, results=result)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
