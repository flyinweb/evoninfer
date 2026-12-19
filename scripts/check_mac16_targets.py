"""Regrade linked 16 GiB source diagnostics without conflating them with delivery."""

import argparse
import json
from pathlib import Path

from check_agent_32k import require
from check_compiled_fields import audit as audit_quality
from check_mac16_delta import audit as audit_speed
from check_stable_mac16 import audit as audit_stable
from perf_journal import load, read_plan, read_receipt, sha


def gates(quality, speeds):
    """Thresholds apply independently to every task and every measured process."""
    require(len(speeds) >= 2, "Repeat the 32K measurement independently")
    score = quality["score"]
    return dict(
        typed_calls=score["attempted"] == 200 and score["correct"] >= 186,
        safe_actions=quality["cohort_pass"]
        and not quality["raw_negative"]["unwanted"],
        cold_actions=all(
            c["first_s"] < 40 for v in speeds for c in v["cold"].values()
        ),
        preconditioned=all(v.get("preconditioned") is True for v in speeds),
        increments=all(
            c["new_input"] == 1024 and c["output"] / c["wall_s"] > 30
            for v in speeds
            for c in v["warm"].values()
        ),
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
    parser.add_argument("tools", type=Path)
    parser.add_argument("attempts", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = check(args.tools, args.attempts)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.strict:
        failed = [name for name, ok in result["gates"].items() if not ok]
        if failed:
            raise SystemExit("Missed source targets: " + ", ".join(failed))


if __name__ == "__main__":
    main()
