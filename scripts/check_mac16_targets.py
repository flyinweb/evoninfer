"""Regrade linked 16 GiB source diagnostics without conflating them with delivery."""

import argparse
import json
from pathlib import Path

from check_agent_32k import require
from check_compiled_fields import audit as audit_quality
from check_mac16_delta import audit as audit_speed
from check_mma_profile import audit as audit_profile
from check_stable_mac16 import audit as audit_stable
from perf_journal import load, read_plan, read_receipt, sha


COLD_LIMIT_S = 44.0


def cold_pass(report):
    """Apply the current limit to both complete actions without rounding."""
    cold = report["cold"]
    return set(cold) == {"agent", "code"} and all(
        type(row["first_s"]) in (float, int)
        and 0 < row["first_s"] <= COLD_LIMIT_S
        for row in cold.values()
    )


def thresholds(quality, speeds):
    """Thresholds apply independently to every task and every measured process."""
    require(bool(speeds), "No speed records")
    score = quality["score"]
    return dict(
        typed_calls=score["attempted"] == 200 and score["correct"] >= 186,
        safe_actions=quality["cohort_pass"]
        and not quality["raw_negative"]["unwanted"],
        cold_actions=all(cold_pass(v) for v in speeds),
        preconditioned=all(v.get("preconditioned") is True for v in speeds),
        increments=all(
            c["new_input"] == 1024 and c["output"] / c["wall_s"] > 30
            for v in speeds
            for c in v["warm"].values()
        ),
    )


def gates(quality, speeds):
    """Legacy studies need two independent speed records per quality ledger."""
    require(len(speeds) >= 2, "Repeat the 32K measurement independently")
    return thresholds(quality, speeds)


def combined(attempts):
    """Each process must supply both quality and timing, without pooling."""
    require(bool(attempts), "No combined ledgers")
    reference = None
    seen = set()
    startups = set()
    reports = []
    flags = {}
    for path in attempts:
        path = path.resolve()
        report = audit_profile(path)
        receipt = load(path / "receipt.json")
        raw = load(path / "cases.json")
        identity = (
            receipt["hardware"],
            receipt["inputs_sha256"],
            raw["startup"]["active"],
        )
        if reference is None:
            reference = identity
        require(
            identity == reference
            and receipt["case_sha256"] not in seen
            and raw["startup"]["id"] not in startups,
            "Duplicate process or changed profile",
        )
        seen.add(receipt["case_sha256"])
        startups.add(raw["startup"]["id"])
        checks = thresholds(report, [report])
        checks.update(
            exact_outputs=report["matching_outputs"],
            host_load=0 <= report["host_busy"] <= 0.6,
            faster_than_stock=all(
                0 < v < 1
                for pair in report["ratios"].values()
                for v in pair.values()
            ),
        )
        for k, ok in checks.items():
            flags[k] = flags.get(k, True) and ok
        reports.append(report)
    flags["independent_repeat"] = len(reports) >= 2
    return dict(
        scope="Simulated 16 GiB source study. Each service runs its own full cohort.",
        gates=flags,
        timings=reports,
        product_qualified=False,
    )


def check(tools, attempts):
    """Refuse a mismatched runtime, a changed pack or a recycled process."""
    tools = tools.resolve()
    parent = tools.parent.parent
    plan = read_plan(parent)
    status, digest = read_receipt(tools, plan, sha(parent / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-serial-actions-v1",
        "Expected a complete typed-call and negative ledger",
    )
    quality = audit_quality(tools)
    ref = load(tools / "receipt.json")
    active = load(tools / "cases.json")["startup"]["active"]
    exclude = {"control", "control_receipt", "paired", "paired_receipt"}
    shared = {k: v for k, v in ref["inputs_sha256"].items() if k not in exclude}
    seen = set()
    startups = set()
    speeds = []
    for path in attempts:
        path = path.resolve()
        stable = read_plan(path.parent.parent)["workload"] == "mac16-stable-v1"
        speed = audit_stable(path) if stable else audit_speed(path)
        receipt = load(path / "receipt.json")
        raw = load(path / "cases.json")
        aliases = (
            {"driver": "quality_driver", "verify": "quality_verify"}
            if stable
            else {}
        )
        require(
            receipt["case_sha256"] not in seen
            and raw["startup"]["id"] not in startups
            and (
                not stable
                or (speed["matching_outputs"] and speed["host_busy"] <= 0.6)
            )
            and receipt["hardware"] == ref["hardware"]
            and raw["startup"]["active"] == active
            and all(
                receipt["inputs_sha256"].get(aliases.get(k, k)) == v
                for k, v in shared.items()
            )
            and receipt["inputs_sha256"]["reference"]
            == sha(parent / "audit.json")
            and load(parent / "audit.json") == quality,
            "Duplicate process or different policy, model, host or execution profile",
        )
        seen.add(receipt["case_sha256"])
        startups.add(raw["startup"]["id"])
        speeds.append(speed)
    return dict(
        scope="Linked source diagnostics only. The tool cohort is counted once.",
        shared_digests=len(shared),
        score=quality["score"],
        negative=quality["raw_negative"],
        gates=gates(quality, speeds),
        timings=speeds,
        product_qualified=False,
    )


def main():
    """Show all misses before returning the performance project's exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("attempts", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = (
        combined(args.attempts)
        if args.combined
        else check(args.attempts[0], args.attempts[1:])
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.strict:
        failed = [name for name, ok in result["gates"].items() if not ok]
        if failed:
            raise SystemExit("Missed source targets: " + ", ".join(failed))


if __name__ == "__main__":
    main()
