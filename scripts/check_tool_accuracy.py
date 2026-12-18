"""Regrade a full local tool ledger before considering a 16 GiB weight pack."""

import argparse
from pathlib import Path

import tool_accuracy as gate
from agent_32k_cases import KINDS, fingerprint
from check_agent_32k import require, validate_case
from perf_journal import ROOT, load, read_receipt, sha


def grade(data, expected):
    """Verify raw responses and both separate 32K tasks under the real guard."""
    require(
        "error" not in data and data["options"] == {}, "Not a product API run"
    )
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Reader or guard mismatch",
    )
    rows = data["tools"]
    score = gate.score(rows, expected)
    require(score == data["score"], "Wrong totals")
    require(len(rows) == gate.COUNT, "Incomplete tool run")
    failures = []
    for row, (key, body, answer) in zip(rows, expected, strict=True):
        reason = gate.verdict(row, answer)
        require(
            row["input_sha256"] == fingerprint(dict(body, stream=False))
            and row["reason"] == reason,
            "Wire input or verdict mismatch",
        )
        if reason != "pass":
            failures.append((key, reason))
    print(data["name"], score["correct"], "/", gate.COUNT, failures)
    require(
        [c["kind"] for c in data["long"]] == list(KINDS), "Missing 32K tasks"
    )
    for case in data["long"]:
        validate_case(case)
    require(score["eligible"], "Below 198 correct first calls out of 200")


def check(path):
    """Require an intact journal attempt and a matching pack identity."""
    path = path.resolve()
    study = path.parents[1]
    plan = study / "plan.json"
    spec = load(plan)
    status, digest = read_receipt(path, spec, sha(plan))
    require(
        status == "complete"
        and digest
        and spec["workload"] == "mac16-first-call-v2",
        "Unqualified journal attempt",
    )
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    inputs = receipt["inputs_sha256"]
    require(
        data["host"] == receipt["hardware"]
        and spec["command"][-2] == data["name"]
        and data["name"] in {"control", "layer", "expert"},
        "Wrong arm",
    )
    for key in (
        "data",
        "answers",
        "gate",
        "grader",
        "schema",
        "grade",
        "agent_32k_cases.py",
    ):
        require(
            inputs[key] == sha(ROOT / spec["inputs"][key]),
            "Changed fixtures or evaluator",
        )
    if data["name"] != "control":
        require(
            inputs["pack"] == data["pack_sha256"]
            and inputs["ngram"] == inputs["base2"],
            "Pack or PLE mismatch",
        )
    grade(data, gate.cohort())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    try:
        check(parser.parse_args().attempt)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Tool qualification failed: {exc}\n")
