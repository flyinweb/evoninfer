"""Enforce the frozen AX-03 decision without pooling independent attempts."""

import argparse
import json
from pathlib import Path

from check_agent_32k import require
from check_frozen_mma import audit as frozen
from check_guarded_mma import audit as guarded
from perf_journal import load


def assess(attempts):
    """Separate reproduction, tool safety and the original absolute target."""
    require(bool(attempts), "Provide at least one frozen service attempt")
    reports = []
    identities = {}
    seen, processes = set(), set()
    for path in attempts:
        name = load(path.parent.parent / "plan.json")["workload"]
        require(
            name in {"mac16-frozen-mma-v1", "mac16-guarded-mma-v2"},
            "Unknown candidate",
        )
        raw = load(path / "cases.json")
        receipt = load(path / "receipt.json")
        identity = (
            receipt["inputs_sha256"],
            receipt["hardware"],
            raw["startup"]["active"],
        )
        require(
            identities.setdefault(name, identity) == identity
            and receipt["case_sha256"] not in seen
            and raw["startup"]["id"] not in processes,
            "Duplicate service or changed inputs",
        )
        seen.add(receipt["case_sha256"])
        processes.add(raw["startup"]["id"])
        report = (frozen if name == "mac16-frozen-mma-v1" else guarded)(path)
        reports.append(dict(attempt=path.name, workload=name, **report))
    full = [r for r in reports if r["workload"] == "mac16-frozen-mma-v1"]
    engineered = [r for r in reports if r["workload"] == "mac16-guarded-mma-v2"]
    gates = dict(
        original_reproduced=bool(full) and all(r["repeat_pass"] for r in full),
        typed_first_calls=bool(full)
        and all(
            r["score"]["correct"] >= 186 and r["score"]["attempted"] == 200
            for r in full
        ),
        safe_abstentions=bool(full)
        and all(
            r["cohort_pass"]
            and not r["raw_negative"]["unwanted"]
            and not r["raw_negative"]["truncated"]
            for r in full
        ),
        engineered_repeats=len(engineered) >= 2
        and all(r["repeat_pass"] for r in engineered),
        incremental=all(r["warm_pass"] for r in reports),
        exact_frozen_outputs=all(r["matching_frozen"] for r in reports),
    )
    return dict(
        gates=gates,
        challenge_under_40s=all(r["cold_pass"] for r in reports),
        source_only=True,
        product_qualified=False,
        reports=reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path, nargs="+")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = assess(args.attempts)
    print(json.dumps(result, indent=2, allow_nan=False))
    failures = [k for k, v in result["gates"].items() if not v]
    if args.strict and failures:
        raise SystemExit(
            "Failed frozen candidate checks: " + ", ".join(failures)
        )
