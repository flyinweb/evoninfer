"""Recompute paired Work correctness and side-effect counts from raw replies."""

import argparse
import json
from pathlib import Path

from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import load, read_plan, read_receipt, sha
from screen_work_checkpoints import CASES, body, grade
from screen_work_conflicts import CASES as CONFLICTS
from screen_work_references import ALL_CASES
from screen_work_transfer import CASES as TRANSFER

SUITES = {
    "mac16-work-transfer-v1": TRANSFER,
    "mac16-work-references-v1": ALL_CASES,
    "mac16-work-checkpoint-correctness-v1": CASES,
    "mac16-work-conflicts-v1": CONFLICTS,
}


def compare(rows, cases):
    """Reject omissions and rescore the observed calls without executing them."""
    require(len(rows) == 2 * len(cases), "Incomplete Work pairs")
    paired = {}
    for i, (name, summary, question, expected) in enumerate(cases):
        digest = fingerprint(body(summary, question))
        pair = {}
        for j, row in enumerate(rows[2 * i : 2 * i + 2]):
            project = bool((i + j) % 2)
            require(
                row["case"] == name
                and row["projected"] is project
                and row["input_sha256"] == digest
                and row["status"] == 200,
                "Mismatched Work request",
            )
            reason = grade(row["choice"], expected)
            require(reason == row["reason"], "Changed Work verdict")
            calls = row["choice"]["message"].get("tool_calls")
            pair[project] = dict(
                passed=reason == "pass",
                wrong_target=reason
                in {"argument-value", "missing-argument", "extra-argument"},
                unexpected=bool(calls)
                and (
                    not isinstance(expected, dict)
                    or reason
                    in {
                        "call-count",
                        "function",
                        "malformed-call",
                        "invalid-call",
                    }
                ),
            )
        require(name not in paired, "Duplicate case")
        paired[name] = pair
    return {
        label: dict(
            passed=sum(p[arm]["passed"] for p in paired.values()),
            total=len(paired),
            failures=[
                name for name, p in paired.items() if not p[arm]["passed"]
            ],
            wrong_targets=[
                name for name, p in paired.items() if p[arm]["wrong_target"]
            ],
            unexpected=[
                name for name, p in paired.items() if p[arm]["unexpected"]
            ],
        )
        for arm, label in enumerate(("original", "projected"))
    }


def audit(path):
    """Require a completed guarded source run and real checkpoint fixtures."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(status == "complete" and digest, "Incomplete receipt")
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["simulated_ram"] is True
        and data["host"] == load(path / "receipt.json")["hardware"]
        and data["startup"]["status"] == "pass"
        and active["weights"] == "GGUF UD-IQ1_S"
        and active["slots"] == 1
        and active["context"] == 32768
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Invalid Work probe configuration",
    )
    return compare(data["rows"], SUITES[plan["workload"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    print(json.dumps(audit(parser.parse_args().attempt), indent=2))
