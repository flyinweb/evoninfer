"""Account for decode and prefill overlap on previously observed Agent arrivals."""

import argparse
import json
import math
from pathlib import Path

import performance_lint as gate
from check_m2_uplift import reviewed
from measure_m2_agent import CONTROL
from measure_m2_batch_opportunities import opportunity_groups
from perf_journal import save, sha
from score_agent_trials import pool_trials


def group_savings(rows):
    """Optimistic phase timings at a fixed dispatch grouping, without arrival simulation."""
    prefill = [r["prefill_s"] for r in rows]
    decode = [r["decode_s"] for r in rows]
    serial = sum(prefill) + sum(decode)
    ideal_prefill = sum(prefill) - max(prefill)
    ideal_decode = sum(decode) - max(decode)
    # The asynchronous case does not insert a barrier between every member's phases.
    async_best = serial - max(
        p + d for p, d in zip(prefill, decode, strict=True)
    )
    capped = {}
    for rate in (1.25, 1.5, 2.0):
        new = max(sum(prefill) / rate, max(prefill)) + max(
            sum(decode) / rate, max(decode)
        )
        capped[str(rate)] = max(0.0, serial - new)
    return dict(
        prefill_saved_s=ideal_prefill,
        decode_saved_s=ideal_decode,
        lockstep_saved_s=ideal_prefill + ideal_decode,
        independent_saved_s=async_best,
        capped_saved_s=capped,
    )


def main():
    """Validate every source ticket, phase and original grouping before pooled arithmetic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source, receipt = reviewed(args.source)
    frozen = json.loads(CONTROL.read_bytes())
    arms = source["arms"]
    if (
        tuple(a["seed"] for a in arms) != gate.SEEDS
        or source["hardware"] != frozen["hardware"]
    ):
        raise ValueError("Incomplete source cohorts or mismatched hardware")
    report = dict(
        hardware=source["hardware"],
        source_case_sha256=sha(args.source),
        receipt_sha256=sha(args.source.with_name("receipt.json")),
        arms=[],
        cohorts={},
    )
    if receipt["case_sha256"] != report["source_case_sha256"]:
        raise ValueError("Changed source case ledger")
    for arm in arms:
        trial = arm["trial"]
        case_ids = {req["id"] for c in trial["cases"] for req in c["requests"]}
        rows = {r["request_id"]: r for r in arm["timeline"]}
        groups = opportunity_groups(arm["timeline"])
        if (
            groups != arm["groups"]
            or not arm["warmup_passed"]
            or case_ids != rows.keys()
            or trial["passed"] != 8
            or len(case_ids) != 16
        ):
            raise ValueError("Missing or inconsistent grouped source requests")
        out = dict(
            seed=arm["seed"],
            correct=trial["passed"],
            wall_s=trial["wall_s"],
            groups=[],
        )
        for g in groups:
            members = [rows[r] for r in g["requests"]]
            savings = group_savings(members)
            if not math.isclose(
                g["ideal_prefill_saved_s"],
                savings["prefill_saved_s"],
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "Prefill accounting differs from the recorded opportunity"
                )
            out["groups"].append(
                dict(
                    requests=g["requests"],
                    client_slots=[r["session_slot"] for r in members],
                    tickets=[r["ticket"] for r in members],
                    turns=[r["turn"] for r in members],
                    **savings,
                )
            )
        report["arms"].append(out)
    for cohort, seeds in {**gate.GROUPS, "pooled": gate.SEEDS}.items():
        reference = {
            "trials": [t for t in frozen["trials"] if t["seed"] in seeds]
        }
        selected = [a for a in arms if a["seed"] in seeds]
        base = pool_trials([a["trial"] for a in selected], reference)
        historical = pool_trials(
            [t["fused"] for t in reference["trials"]], reference
        )
        measured = [a for a in report["arms"] if a["seed"] in seeds]
        wall = sum(a["wall_s"] for a in measured)
        passed = sum(a["correct"] for a in measured)
        groups = [g for a in measured for g in a["groups"]]
        values = {
            k: sum(g[k] for g in groups)
            for k in (
                "prefill_saved_s",
                "decode_saved_s",
                "lockstep_saved_s",
                "independent_saved_s",
            )
        }
        for rate in ("1.25", "1.5", "2.0"):
            values["phase_speedup_" + rate] = sum(
                g["capped_saved_s"][rate] for g in groups
            )
        report["cohorts"][cohort] = dict(
            passed=passed,
            wall_s=wall,
            observed_jobs_per_min=base["correct_per_minute"],
            needed_self_saved_s=wall - wall / 1.4,
            needed_historical_saved_s=wall
            - 60 * passed / (1.4 * historical["correct_per_minute"]),
            scenarios={
                k: dict(
                    saved_s=v, modeled_jobs_per_min=60 * passed / (wall - v)
                )
                for k, v in values.items()
            },
        )
    save(args.output, report)


if __name__ == "__main__":
    main()
