"""Check all negative pairs at 512 tokens without repairing earlier answers."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import screen_single_tool as single
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

ORIGINAL = single.fixtures
COMPARE = single.compare


def fixtures():
    """Keep both orders, both policies and all negatives from the paired run."""
    for key, expected, scoped, body in ORIGINAL():
        if expected is None:
            require(body["max_tokens"] == 160, "Unexpected baseline cap")
            yield key, expected, scoped, dict(body, max_tokens=512)


def compare(rows):
    """Return no positive score for this negative-only experiment."""
    with patch.object(single, "fixtures", fixtures):
        report = COMPARE(rows)
    require(len(rows) == 30, "Missing negative pairs")
    return {key: arm["negative"] for key, arm in report.items()}


def audit(path):
    """Bind all pairs to a reviewed short-cap control and the same weight pack."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-tool-budget-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "selection",
        "budget",
        "negative_runner",
        "guidance",
        "reference",
    ):
        require(
            sha(ROOT / plan["inputs"][key]) == inputs[key],
            "Changed study inputs",
        )
    control = ROOT / plan["inputs"]["reference"]
    single.audit(control.parent)
    previous = load(control)
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"] == previous["host"]
        and data["simulated_ram"] is True
        and data["pack_sha256"] == inputs["pack"] == previous["pack_sha256"]
        and inputs["base2"] == inputs["ngram"]
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Changed engine or guard",
    )
    report = compare(data["rows"])
    require(report == data["report"], "Changed totals")
    before = [r for r in previous["rows"] if r["id"].startswith("irrelevance_")]
    changed = []
    for a, b in zip(before, data["rows"], strict=True):
        require(
            (a["id"], a["scoped"]) == (b["id"], b["scoped"]), "Mismatched pair"
        )
        if a["reason"] != b["reason"]:
            changed.append([a["id"], a["scoped"], a["reason"], b["reason"]])
    return dict(report=report, changed=changed)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        with (
            patch.object(single, "fixtures", fixtures),
            patch.object(single, "compare", compare),
        ):
            single.run(Path(sys.argv[1]))
