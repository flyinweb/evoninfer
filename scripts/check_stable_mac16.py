"""AX-03. Require a completed independent warmup followed by two cold requests."""

import json
import sys
from pathlib import Path

from agent_32k_cases import MIN_INPUT, RESERVE, WINDOW, fingerprint
from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from measure_stable_mac16 import primer
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def validate_primer(data):
    """A server's first model request cannot count as steady-state latency."""
    row = data["primer"]
    require(
        row["input_sha256"] == fingerprint(primer())
        and row["reserve"] == RESERVE
        and row["done"] is True
        and row["finish"] == "stop"
        and row["text"].strip()
        and not row["parts"]
        and row["cached"] == 0
        and MIN_INPUT <= row["prompt"] <= WINDOW - RESERVE
        and row["output"] > 0
        and 0 < row["prefill_s"] <= row["wall_s"] < 600
        and 0
        < data["primer_finished"]
        <= data["cold"][0]["request_started"]
        < data["cold"][1]["request_started"]
        and all(
            c["calls"][0]["input_sha256"] != row["input_sha256"]
            and c["calls"][0]["cached"] == 0
            for c in data["cold"]
        ),
        "Warmup or zero-hit evidence missing",
    )


def audit(path):
    """Keep initialization and primer telemetry outside the request gate."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    name = data["variant"]
    require(
        status == "complete"
        and digest
        and "error" not in data
        and plan["workload"] == "mac16-stable-v1"
        and name in ("stock", "mma")
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_stable_mac16.py",
            "{output}",
            name,
        ]
        and data["width"] == 2048
        and data["metal_sha256"] == hashes["libggml-metal.so"]
        and data.get("sparse_dispatch")
        == ([2048, 2051, 1] if name == "mma" else None)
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
            )
        ),
        "Invalid stable trial",
    )
    validate_primer(data)
    report = grade_execution(data, receipt)
    del report["launch_pass"], report["launch_to_first_action_s"]
    for c in report["cold"].values():
        c["output_per_s"] = c["tokens"] / c["wall_s"]
    matched = outputs(data) == outputs(
        load(ROOT / plan["inputs"]["prior_cases"])
    )
    return dict(
        report,
        variant=name,
        primer_s=data["primer"]["wall_s"],
        primer_tokens=data["primer"]["prompt"],
        matching_outputs=matched,
        preconditioned=True,
        host_busy=receipt["command_cpu"]["host_busy_fraction"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
