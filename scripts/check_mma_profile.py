"""Recompute timing, exact output parity and both cohorts on one reader."""

import json
import sys
from pathlib import Path

import check_compiled_fields as base
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from check_stable_mac16 import validate_primer
from perf_journal import ROOT, load, read_plan, sha


def audit(path):
    """Validate a complete prospective ledger before computing any pass flag."""
    plan = read_plan(path.parent.parent)
    require(
        plan["workload"] == "mac16-mma-profile-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_mma_profile.py",
            "{output}",
        ],
        "Wrong profile plan",
    )
    expected = base.gate.cohort()
    after = base.paired.regrade(path, expected)
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    control = (ROOT / plan["inputs"]["stock_calls"]).parent
    before = base.paired.regrade(control, expected)
    original = load(control / "receipt.json")
    aliases = {"driver": "quality_driver", "verify": "quality_verify"}
    require(
        all(
            inputs[aliases.get(k, k)] == v
            for k, v in original["inputs_sha256"].items()
            if k
            not in {
                "control",
                "control_receipt",
                "paired",
                "paired_receipt",
                "libggml-metal.so",
            }
        )
        and sha(control / "cases.json")
        == inputs["stock_calls"]
        == original["case_sha256"]
        and sha(control / "receipt.json") == inputs["stock_receipt"]
        and all(
            inputs[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "profile",
                "profile_grade",
                "serial",
                "compiled",
                "guidance",
                "negative",
                "negative_runner",
                "grounding",
                "driver",
                "grade",
                "agent_32k_cases.py",
                "qualification",
                "gguf.py",
                "measure_agent_32k.py",
                "runner",
                "delta",
                "delta_grade",
                "stable_grade",
                "prior_cases",
                "stripe_grade",
                "verify",
                "shader",
                "overlay",
                "build",
                "stable_control",
                "merge",
            )
        )
        and data["pack_sha256"] == inputs["pack"]
        and inputs["base2"] == inputs["ngram"]
        and data["sparse_dispatch"] == [2048, 2051, 1]
        and data["metal_sha256"] == inputs["libggml-metal.so"]
        and "error" not in data
        and data["variant"] == "profile-mma"
        and data["width"] == 2048
        and data["startup"]["active"]
        == load(control / "cases.json")["startup"]["active"],
        "Reader, cohort or reference mismatch",
    )
    validate_primer(data)
    speed = grade_execution(data, receipt)
    del speed["launch_pass"], speed["launch_to_first_action_s"]
    matched = outputs(data) == outputs(
        load(ROOT / plan["inputs"]["prior_cases"])
    )
    stock = load(ROOT / plan["inputs"]["stable_control"])
    ratios = {
        k: {m: v[m] / stock["cold"][k][m] for m in ("prefill_s", "first_s")}
        for k, v in speed["cold"].items()
    }
    require(
        all(
            r["fixture_sha256"] == fingerprint(body)
            for r, (_, body, _) in zip(data["tools"], expected, strict=True)
        ),
        "Changed fixture",
    )
    score = base.policy.verify(data["tools"], expected, data["score"], inputs)
    negatives = base.negatives(data["negatives"], base.trial.holdout())
    raw = base.raw_failures(data["negatives"])
    errors = sum("error" in r for r in (*data["tools"], *data["negatives"]))
    lengths = sum(r.get("finish") == "length" for r in data["tools"])
    return dict(
        **speed,
        matching_outputs=matched,
        preconditioned=True,
        ratios=ratios,
        host_busy=receipt["command_cpu"]["host_busy_fraction"],
        score=score,
        paired=base.paired.compare(before, after),
        negatives=negatives,
        raw_negative=raw,
        reader_errors=errors,
        positive_lengths=lengths,
        cohort_pass=score["eligible"]
        and negatives["eligible"]
        and not errors
        and not lengths
        and not raw["unwanted"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
