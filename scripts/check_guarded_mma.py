"""Validate cold and incremental output fidelity after production hardening."""

import json
import sys
from pathlib import Path

from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from check_stable_mac16 import audit as original
from check_stable_mac16 import validate_primer
from measure_frozen_mma import REFERENCE
from measure_short_admission import SAMPLES, SECONDS, allowed
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def environment(data):
    """Verify headroom during each request including the separate primer."""
    cases = data["cold"] + data["warm"]
    rows = [data["primer"]] + [r for c in cases for r in c["calls"]]
    checks = [data["admission"], data["primer"]["before"]] + [
        c["calls"][0]["before"] for c in cases
    ]
    require(
        len(checks) == 6
        and len(rows) == 13
        and all(
            len(group) == SAMPLES and all(allowed(x, SECONDS) for x in group)
            for group in checks
        )
        and all(allowed(r["host"], r["wall_s"]) for r in rows),
        "Busy or incomplete service run",
    )
    return {
        f"{mode}_{case['kind']}": case["calls"][0]["host"]["host_busy_fraction"]
        for mode in ("cold", "warm")
        for case in data[mode]
    }


def audit(path):
    """Fail closed on missing runtime identity or silent vector fallback."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    reference = original(REFERENCE)
    before = load(REFERENCE / "receipt.json")
    hashes = receipt["inputs_sha256"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-guarded-mma-v2"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_guarded_mma.py",
            "{output}",
        ]
        and hashes["frozen_receipt"] == sha(REFERENCE / "receipt.json")
        and hashes["frozen_cases"] == before["case_sha256"]
        and all(
            hashes[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "guarded",
                "guard_grade",
                "guard_builder",
                "guard_policy",
                "guard_patch",
                "installer",
                "admission",
                "host_meter",
                "cores",
                "serial",
            )
        )
        and all(
            hashes[k] == v
            for k, v in before["inputs_sha256"].items()
            if k != "libggml-metal.so"
        )
        and data["variant"] == "guarded"
        and data["metal_sha256"]
        == hashes["libggml-metal.so"]
        != before["inputs_sha256"]["libggml-metal.so"]
        and data["pack_sha256"] == hashes["pack"]
        and data["mapped_pack"] is True
        and "EvonInfer IQ1 Metal matrix rows=2048" in data["dispatch"]
        and set(data["dispatch"])
        <= {
            "EvonInfer IQ1 Metal matrix rows=2048",
            "EvonInfer IQ1 Metal matrix rows=1024",
        }
        and "error" not in data,
        "Changed candidate, reader or fallback",
    )
    validate_primer(data)
    busy = environment(data)
    speed = grade_execution(data, receipt)
    del speed["launch_pass"], speed["launch_to_first_action_s"]
    matched = outputs(data) == outputs(load(REFERENCE / "cases.json"))
    ratios = {
        k: v["first_s"] / reference["cold"][k]["first_s"]
        for k, v in speed["cold"].items()
    }
    return dict(
        **speed,
        matching_frozen=matched,
        first_request_ratios=ratios,
        host_busy=busy,
        dispatch=data["dispatch"],
        repeat_pass=matched
        and max(ratios.values()) <= 1.05
        and speed["warm_pass"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
