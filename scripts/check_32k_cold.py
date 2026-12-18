"""Regrade both orders of the IQ1_S cold 32K experiment."""

import math
from pathlib import Path

from check_agent_32k import require, validate_arm, validate_case
from perf_journal import load, read_receipt, sha

STUDIES = Path(__file__).resolve().parents[1] / "docs/performance/experiments"


def arm_metrics(arm, host):
    """Reject non-cold prompts and partial grades before summing any timing."""
    cases = validate_arm(arm, host)
    active = arm["startup"]["active"]
    require(
        arm["tier"] == 16
        and arm["control"] is (arm["width"] == 512)
        and arm["verified_process"] is True
        and active["prompt_microbatch"] == arm["width"]
        and active["recurrent_checkpoints"] == 2
        and active["persistent_prefix"] is True
        and active["compact_prefill"] is True
        and active["ple_cache_mib"] == 64
        and active["joined_tail"] is True
        and active["recirculation"] is False
        and active["kernel"] == "llama.cpp b13104 · Metal"
        and arm["guard"]["peak_bytes"] < 12 << 30,
        "Wrong IQ1_S reader, guard or batch",
    )
    times = []
    wall = output = 0
    for case in cases:
        metrics = validate_case(case)
        row = case["calls"][0]
        cold = row["prefill_s"]
        require(
            row["prompt"] == {"agent": 27703, "code": 27761}[case["kind"]]
            and row["cached"] == 0
            and math.isfinite(cold)
            and 0 < cold <= row["wall_s"],
            "Expected cold prefill",
        )
        times.append(cold)
        output += metrics["tokens"]
        wall += metrics["wall_s"]
    return times, wall, output


def agent_budget(arm):
    """Quantify first-prefill headroom if every other measured cost stays fixed."""
    case = arm["cases"][0]
    require(case["kind"] == "agent", "Expected Agent first")
    result = validate_case(case)
    row = case["calls"][0]
    limit = result["tokens"] / 30
    remaining = limit - (result["wall_s"] - row["prefill_s"])
    return {
        "agent_output_tok_s": result["tokens"] / result["wall_s"],
        "agent_total_budget_s": limit,
        "agent_prefill_budget_s": remaining,
        "required_input_tok_s": row["prompt"] / remaining
        if remaining > 0
        else None,
    }


def comparison(data, order):
    """Apply the paired 5 percent decision rule without dropping either task."""
    host = data["host"]
    require(
        data["schema"] == "evoninfer.cold-32k.v1"
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and [a["width"] for a in data["arms"]] == list(order),
        "Bad reference host or order",
    )
    arms = {arm["width"]: arm for arm in data["arms"]}
    old, baseline, _ = arm_metrics(arms[512], host)
    new, candidate, output = arm_metrics(arms[2048], host)
    require(
        all(t < ref for t, ref in zip(new, old, strict=True))
        and sum(new) <= 0.95 * sum(old)
        and candidate < baseline,
        "2048 failed the paired cold decision rule",
    )
    return {
        "prefill_s": [sum(old), sum(new)],
        "wall_s": [baseline, candidate],
        "output_tok_s": output / candidate,
        **agent_budget(arms[2048]),
    }


def reviewed(study, attempt):
    """Bind the accepted ledger to its reviewed receipt and matching task code."""
    root = STUDIES / study
    path = root / "attempts" / attempt
    plan = load(root / "plan.json")
    status, digest = read_receipt(path, plan, sha(root / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    require(
        status == "complete"
        and digest == sha(path / "cases.json")
        and load(root / "review.json")["attempts"][attempt]
        == sha(path / "receipt.json")
        and receipt["hardware"] == data["host"]
        and plan["workload"] == study + "-v1"
        and all(
            receipt["inputs_sha256"][k] == sha(STUDIES.parents[2] / v)
            for k, v in plan["inputs"].items()
            if v.startswith("scripts/")
        ),
        "Unbound cold ledger",
    )
    return data, receipt["inputs_sha256"]


def main():
    """Compare fixed reviewed attempts, with identical reader and task inputs."""
    first, control = reviewed(
        "qwen-32k-cold-batch", "20261217T161234Z-6a492fcc"
    )
    second, repeat = reviewed("qwen-32k-cold-wide", "20261217T163119Z-c01a6a97")
    # The second wrapper has an IQ2-only formatting branch. Pin both revisions
    # and check exact IQ1 input sizes and payloads above.
    require(
        (control["gguf.py"], repeat["gguf.py"])
        == (
            "a595911b5a34bc642c5cb54bd1d35489ed5c26eea806d1ea9211cea21e9fb9a6",
            "cbad7fb6dfaebc4d8feca74958d0b0c1f87bd6aea22c49f4b04c40b7c5f14af4",
        ),
        "Changed GGUF wrapper",
    )
    require(
        all(
            repeat.get("cold_driver" if k == "driver" else k) == v
            for k, v in control.items()
            if k not in ("gguf.py",)
        ),
        "Reader inputs changed between orders",
    )
    print(comparison(first, (512, 1024, 2048)))
    print(comparison(second, (2048, 512, 4096, 8192)))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
