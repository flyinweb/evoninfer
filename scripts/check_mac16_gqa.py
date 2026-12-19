"""Regrade grouped-query diagnostics without qualifying a release or speedup."""

import json
import sys
from pathlib import Path

from check_agent_32k import require
from check_mac16_delta import grade_execution
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def audit(path):
    """Check module identity and observed geometry before replaying both jobs."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    data, receipt = load(path / "cases.json"), load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    require(
        status == "complete"
        and digest
        and "error" not in data
        and plan["workload"] == "mac16-gqa-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_mac16_gqa.py",
            "{output}",
        ]
        and data["width"] == 2048
        and data["metal_sha256"] == hashes["libggml-metal.so"]
        and data["pack_sha256"]
        == hashes["pack"]
        == load(study.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and hashes["ngram"] == hashes["base2"]
        and all(
            hashes[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "driver",
                "runner",
                "serial",
                "delta",
                "grade",
                "agent_32k_cases.py",
                "merge",
                "reference",
                "overlay",
                "historical",
                "delta_grade",
                "gqa_grade",
                "verify",
            )
        ),
        "Invalid GQA experiment",
    )
    rows, selected, groups = data["sparse_dispatch"]
    require(
        rows == 2048 and 0 < selected <= 4096 and groups == 4, "Sparse geometry"
    )
    summary = grade_execution(data, receipt)
    prior = load(ROOT / plan["inputs"]["historical"])
    ratios = {
        k: v["prefill_s"] / prior["cold"][k]["prefill_s"]
        for k, v in summary["cold"].items()
    }
    return dict(
        summary,
        prefill_ratio_to_history=ratios,
        repeat_eligible=summary["warm_pass"] and max(ratios.values()) <= 0.95,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
