"""Replay the long-only matrix candidate without changing historical grades."""

import json
import sys
from pathlib import Path

from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from check_stable_mac16 import validate_primer
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def audit(path):
    """Regrade separately from the isolated matrix measurement."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    require(
        status == "complete"
        and digest
        and "error" not in data
        and plan["workload"] == "mac16-long-mma-v1"
        and plan["command"]
        == [".venv/bin/python", "-u", "scripts/measure_long_mma.py", "{output}"]
        and data["width"] == 4096
        and data["variant"] == "long-mma"
        and data["metal_sha256"] == hashes["libggml-metal.so"]
        and data["sparse_dispatch"] == [4096, 2051, 1]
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
                "delta_grade",
                "stripe_grade",
                "prior_cases",
                "verify",
                "shader",
                "overlay",
                "build",
                "stable_grade",
                "measure_agent_32k.py",
                "long_builder",
                "long_driver",
                "long_grade",
                "stable_control",
            )
        ),
        "Invalid long trial",
    )
    validate_primer(data)
    report = grade_execution(data, receipt)
    del report["launch_pass"], report["launch_to_first_action_s"]
    control = load(ROOT / plan["inputs"]["stable_control"])
    for c in report["cold"].values():
        c["output_per_s"] = c["tokens"] / c["wall_s"]
    matched = outputs(data) == outputs(
        load(ROOT / plan["inputs"]["prior_cases"])
    )
    ratios = {
        k: {m: v[m] / control["cold"][k][m] for m in ("prefill_s", "first_s")}
        for k, v in report["cold"].items()
    }
    return dict(
        report,
        variant=data["variant"],
        primer_s=data["primer"]["wall_s"],
        primer_tokens=data["primer"]["prompt"],
        matching_outputs=matched,
        preconditioned=True,
        ratios=ratios,
        host_busy=receipt["command_cpu"]["host_busy_fraction"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
