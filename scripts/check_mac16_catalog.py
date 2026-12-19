"""Check AX-02/05 prefix reuse independently of the full agent quality gate."""

import json
import sys
from pathlib import Path

import check_mac16_nested as nested
import measure_mac16_catalog as study
from check_agent_32k import require
from check_mac16_checkpoints import trace
from perf_journal import ROOT, load, sha

STUDY = ROOT / "docs/performance/experiments/mac16-catalog"


def pair(plain, strict):
    """Reject missing coverage and one-sided receipts without fabricating a miss."""
    matched = []
    ok = True
    for a, b in zip(plain, strict, strict=True):
        require(
            a["initial"] == b["initial"] and a["phase"] == b["phase"],
            "Different tasks",
        )
        if a["phase"] == "negative":
            continue
        if a["structure"] is None or b["structure"] is None:
            ok &= a["structure"] is b["structure"]
            continue
        matched.append(a["cached"][1])
        ok &= (
            a["cached"][1] == b["cached"][1] >= 27000
            and a["common_prefix"][1] == b["common_prefix"][1]
        )
    return dict(matched=matched, passed=bool(matched) and ok)


def audit(path):
    """Bind the original replay logic, raw turns and checkpoint choices."""
    plan = load(STUDY / "plan.json")
    receipt = load(path / "receipt.json")
    for key in ("catalog", "nested_grader", "edit_grader"):
        require(
            sha(ROOT / plan["inputs"][key]) == receipt["inputs_sha256"][key],
            "Changed study input",
        )
    with study.fixtures():
        report = nested.audit(
            path, directory=STUDY, workload="mac16-catalog-v1"
        )
    # The inherited fixture updates two earlier dependencies before the late
    # target, so this is a cumulative edit rather than a tail-only benchmark.
    for workloads in report["results"].values():
        for task in workloads.values():
            task["cumulative_edit"] = task.pop("late_edit")
    arms = load(path / "cases.json")["arms"]
    hits = {}
    comparisons = {}
    for kind in ("agent", "code"):
        comparisons[kind] = pair(
            *(
                report["results"][arm][kind]["jobs"]
                for arm in ("control", "strict")
            )
        )
        hits[kind] = []
        for arm in arms:
            (edit,) = [
                r
                for r in arm["cases"]
                if r["kind"] == kind and r["phase"] == "repeat"
            ]
            event = trace(edit["calls"][0], edit["trace"][0])
            hits[kind].append(
                dict(selected=event["selected"], cached=event["past"])
            )
    prefix_ok = (
        all(p["passed"] for p in comparisons.values())
        and all(
            i["selected"] > 0 and i["cached"] > 0
            for rows in hits.values()
            for i in rows
        )
        and all(
            not c["truncated"] and not c["unwanted_followups"]
            for c in report["counts"].values()
        )
    )
    report.update(
        pairs=comparisons,
        edits=hits,
        keep_catalog=prefix_ok,
        complete_candidate=report.pop("retain") and prefix_ok,
    )
    return report


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
