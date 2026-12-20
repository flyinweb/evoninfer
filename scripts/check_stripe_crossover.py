"""Regrade each AX-03 crossover arm and retain order-specific regressions."""

import json
import sys
from datetime import datetime
from pathlib import Path

from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def grade(arms, receipt, reference):
    """Require matching full jobs across four sequential process launches."""
    require(
        [a["name"] for a in arms] == ["stock", "stripe", "stripe", "stock"],
        "Order",
    )
    hashes = receipt["inputs_sha256"]
    require(hashes["stock"] != hashes["libggml-metal.so"], "Identical modules")
    ids = set()
    end = datetime.fromisoformat(receipt["started_at"])
    summaries = []
    for arm in arms:
        data = arm["trial"]
        start = datetime.fromisoformat(arm["started"])
        finish = datetime.fromisoformat(arm["ended"])
        candidate = arm["name"] == "stripe"
        identity = data["startup"]["id"]
        require(
            end <= start < finish <= datetime.fromisoformat(receipt["ended_at"])
            and identity
            and identity not in ids
            and data["width"] == 2048
            and "error" not in data
            and data["pack_sha256"] == hashes["pack"]
            and data["metal_sha256"]
            == hashes["libggml-metal.so" if candidate else "stock"]
            and data.get("sparse_dispatch")
            == ([2048, 2051, 4] if candidate else None)
            and data["startup"]["active"] == reference["startup"]["active"]
            and all(
                0 <= arm[k]["host_busy_fraction"] <= 0.60
                for k in ("idle", "cpu")
            ),
            "Invalid launch, module, geometry, load or configuration",
        )
        ids.add(identity)
        end = finish
        result = grade_execution(data, receipt)
        elapsed = result["service_ready_s"] + sum(
            call["wall_s"]
            for key in ("cold", "warm")
            for case in data[key]
            for call in case["calls"]
        )
        require(
            elapsed <= arm["cpu"]["wall_s"] <= (finish - start).total_seconds(),
            "Interval",
        )
        for item in result["cold"].values():
            item["output_per_s"] = item["tokens"] / item["wall_s"]
        summaries.append(
            dict(
                name=arm["name"],
                cpu=arm["cpu"]["host_busy_fraction"],
                matched=outputs(data) == outputs(reference),
                **result,
            )
        )
    pairs = []
    for a, b in ((0, 1), (3, 2)):
        base, test = summaries[a], summaries[b]
        pairs.append(
            {
                kind: {
                    metric: test["cold"][kind][metric]
                    / base["cold"][kind][metric]
                    for metric in ("prefill_s", "first_s", "wall_s")
                }
                for kind in ("agent", "code")
            }
        )
    repeatable = all(
        row["prefill_s"] <= 0.98 and row["first_s"] < 1 and row["wall_s"] < 1
        for pair in pairs
        for row in pair.values()
    )
    return dict(
        arms=summaries,
        ratios=pairs,
        kernel_screen=repeatable
        and all(s["matched"] and s["warm_pass"] for s in summaries),
        candidate_cold=all(s["cold_pass"] for s in summaries[1:3]),
        candidate_launch=all(s["launch_pass"] for s in summaries[1:3]),
        product_qualified=False,
    )


def audit(path):
    """Bind the complete crossover to its frozen source, model and controls."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-stripe-crossover-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_stripe_crossover.py",
            "{output}",
        ]
        and hashes["ngram"] == hashes["base2"]
        and hashes["pack"]
        == load(study.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and all(
            hashes[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "cross_driver",
                "cross_grade",
                "driver",
                "runner",
                "reader",
                "serial",
                "delta",
                "grade",
                "agent_32k_cases.py",
                "merge",
                "delta_grade",
                "stripe_grade",
                "prior_cases",
                "verify",
                "shader",
                "overlay",
                "build",
                "host_load",
                "screen_audit",
            )
        ),
        "Crossover provenance",
    )
    return grade(
        load(path / "cases.json")["arms"],
        receipt,
        load(ROOT / plan["inputs"]["prior_cases"]),
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
