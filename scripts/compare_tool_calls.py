"""Audit paired first responses without changing the strict tool rubric."""

import argparse
import json
from collections import Counter
from pathlib import Path

import tool_accuracy as gate
import tool_qualification as policy
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def regrade(attempt, expected):
    """Bind each call to its original wire input and current frozen reference."""
    study = attempt.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(attempt, plan, sha(study / "plan.json"))
    require(status == "complete" and digest, "Incomplete attempt")
    receipt = load(attempt / "receipt.json")
    for key in ("answers", "data", "gate", "grader", "schema"):
        require(
            receipt["inputs_sha256"][key] == sha(ROOT / plan["inputs"][key]),
            "Reference or grading code changed",
        )
    data = load(attempt / "cases.json")
    rows = data["tools"]
    require(len(rows) == gate.COUNT, "Incomplete cohort")
    policy.verify(rows, expected, data["score"], receipt["inputs_sha256"])
    result = {}
    for row, (key, body, answer) in zip(rows, expected, strict=True):
        reason = gate.verdict(row, answer)
        require(
            row["input_sha256"] == fingerprint(dict(body, stream=False))
            and reason == row["reason"],
            "Input or recorded verdict changed",
        )
        result[key] = reason
    return result


def compare(baseline, candidate):
    """Count gains and losses separately, including failures common to both."""
    require(
        baseline and baseline.keys() == candidate.keys(), "Mismatched cases"
    )
    recovered, regressed, shared = [], [], []
    for key, before in baseline.items():
        after = candidate[key]
        if before == "pass" and after != "pass":
            regressed.append(key)
        elif before != "pass" and after == "pass":
            recovered.append(key)
        elif before != "pass":
            shared.append(key)
    return dict(
        count=len(candidate),
        baseline=Counter(baseline.values()),
        candidate=Counter(candidate.values()),
        recovered=recovered,
        regressed=regressed,
        both_failed=shared,
        net_correct=len(recovered) - len(regressed),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    fixtures = gate.cohort()
    print(
        json.dumps(
            compare(
                regrade(args.baseline, fixtures),
                regrade(args.candidate, fixtures),
            ),
            indent=2,
        )
    )
