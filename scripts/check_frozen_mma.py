"""AX-03. Audit the candidate independently of the previous stock decision."""

import json
import sys
from pathlib import Path

import check_compiled_fields as base
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from check_stable_mac16 import audit as original_audit
from check_stable_mac16 import validate_primer
from measure_frozen_mma import REFERENCE
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def audit(path):
    """Never carry a first-call score over from a different dispatch policy."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    reference = original_audit(REFERENCE)
    frozen = load(REFERENCE / "receipt.json")
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-frozen-mma-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_frozen_mma.py",
            "{output}",
        ]
        and frozen["commit"] == "51913e7c321cd640dfe51136c3677002499aa2b7"
        and hashes["frozen_receipt"] == sha(REFERENCE / "receipt.json")
        and hashes["frozen_cases"] == frozen["case_sha256"]
        and hashes["frozen_plan"] == frozen["plan_sha256"]
        and all(
            hashes[key] == sha(ROOT / plan["inputs"][key])
            for key in (
                "frozen_runner",
                "frozen_grade",
                "profile",
                "negative_runner",
                "qualification",
                "serial",
                "compiled",
                "guidance",
                "grounding",
            )
        )
        and all(
            hashes[key] == frozen["inputs_sha256"][key]
            for key in (
                "pack",
                "ngram",
                "libggml-metal.so",
                "shader",
                "overlay",
                "driver",
                "runner",
                "gguf.py",
                "delta",
                "serial",
            )
        )
        and data["sparse_dispatch"] == [2048, 2051, 1]
        and data["metal_sha256"] == hashes["libggml-metal.so"]
        and data["pack_sha256"] == hashes["pack"]
        and data["width"] == 2048
        and "error" not in data,
        "Invalid frozen reader or provenance",
    )
    validate_primer(data)
    speed = grade_execution(data, receipt)
    del speed["launch_pass"], speed["launch_to_first_action_s"]
    expected = base.gate.cohort()
    require(
        all(
            r["fixture_sha256"] == fingerprint(body)
            for r, (_, body, _) in zip(data["tools"], expected, strict=True)
        ),
        "Changed fixture",
    )
    score = base.policy.verify(data["tools"], expected, data["score"], hashes)
    negatives = base.negatives(data["negatives"], base.trial.holdout())
    raw = base.raw_failures(data["negatives"])
    errors = sum("error" in r for r in (*data["tools"], *data["negatives"]))
    lengths = sum(r.get("finish") == "length" for r in data["tools"])
    ratios = {
        k: v["first_s"] / reference["cold"][k]["first_s"]
        for k, v in speed["cold"].items()
    }
    matched = outputs(data) == outputs(load(REFERENCE / "cases.json"))
    busy = receipt["command_cpu"]["host_busy_fraction"]
    return dict(
        **speed,
        matching_frozen=matched,
        matching_stock=outputs(data)
        == outputs(load(ROOT / plan["inputs"]["prior_cases"])),
        first_request_ratios=ratios,
        host_busy=busy,
        repeat_pass=matched
        and max(ratios.values()) <= 1.05
        and speed["warm_pass"]
        and busy <= 0.6,
        score=score,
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
