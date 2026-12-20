"""Audit the matched short-action replay and all local admission intervals."""

import json
import sys
from pathlib import Path

from agent_32k_cases import KINDS
from check_agent_32k import require
from check_mac16_short import audit as prior_audit
from check_mac16_short import grade
from check_stable_mac16 import validate_primer
from measure_short_admission import CEILING, SAMPLES, SECONDS, allowed
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def verify_load(data):
    """Reject busy calls even when the command-wide average is low."""
    rows = [data["primer"]]
    checks = [data["admission"], data["primer"]["before"]]
    for case in data["cold"]:
        checks.append(case["calls"][0]["before"])
        rows.extend(case["calls"])
    require(
        len(checks) == 4
        and all(
            len(samples) == SAMPLES
            and all(allowed(v, SECONDS) for v in samples)
            for samples in checks
        ),
        "Incomplete admission",
    )
    require(
        len(rows) == 7
        and all(allowed(row["host"], row["wall_s"]) for row in rows),
        "Busy or unmeasured request",
    )
    return max(row["host"]["host_busy_fraction"] for row in rows)


def match(data, prior):
    """Compare realized actions without using random call identifiers."""
    require(
        [c["kind"] for c in data["cold"]] == list(KINDS), "Missing workload"
    )
    for case, ref in zip(data["cold"], prior["cold"], strict=True):
        require(
            case["kind"] == ref["kind"]
            and case["observation"] == ref["observation"],
            "Changed work product",
        )
        for row, base in zip(case["calls"], ref["calls"], strict=True):
            require(
                all(
                    row[k] == base[k]
                    for k in (
                        "step",
                        "prompt",
                        "cached",
                        "output",
                        "text",
                        "finish",
                    )
                )
                and [p["function"] for p in row["parts"]]
                == [p["function"] for p in base["parts"]],
                "Changed response or cache boundary",
            )


def audit(path):
    """Recompute the workload against the reviewed but timing-ineligible source."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    prior_path = (ROOT / plan["inputs"]["busy_cases"]).parent
    prior_audit(prior_path)
    prior = load(prior_path / "cases.json")
    old = load(prior_path / "receipt.json")
    data = load(path / "cases.json")
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-short-admission-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_short_admission.py",
            "{output}",
        ]
        and all(inputs[k] == v for k, v in old["inputs_sha256"].items())
        and all(
            inputs[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "admit",
                "admit_grade",
                "host_counter",
                "busy_cases",
                "busy_receipt",
                "busy_review",
            )
        )
        and inputs["busy_cases"] == old["case_sha256"]
        and data["host"] == receipt["hardware"] == old["hardware"]
        and data["simulated_ram"] is True
        and data["variant"] == "stock"
        and "error" not in data
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != prior["startup"]["id"]
        and data["startup"]["hardware"] == prior["startup"]["hardware"]
        and data["startup"]["active"] == prior["startup"]["active"]
        and data["pack_sha256"] == inputs["pack"]
        and data["metal_sha256"] == inputs["libggml-metal.so"]
        and not data["guard"]["blocked"]
        and 0
        < data["guard"]["peak_bytes"]
        <= data["guard"]["limit_bytes"]
        == 12 << 30,
        "Profile mismatch",
    )
    validate_primer(data)
    tasks = {c["kind"]: grade(c) for c in data["cold"]}
    match(data, prior)
    peak = verify_load(data)
    host = receipt["command_cpu"]["host_busy_fraction"]
    return dict(
        tasks=tasks,
        peak_bytes=data["guard"]["peak_bytes"],
        host_busy=host,
        peak_call_busy=peak,
        load_pass=0 <= host <= CEILING,
        all_above_30=all(t["passed_rate"] for t in tasks.values()),
        product_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
