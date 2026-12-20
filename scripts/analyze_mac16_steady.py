"""AX-02/03/12. Bound steady-service latency without rerunning inference."""

import math
import sys
from pathlib import Path

from analyze_mac16_phases import reconcile
from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_mac16_stripe import outputs
from check_stable_mac16 import validate_primer
from perf_journal import ROOT, load, read_receipt, save, sha

STUDY = ROOT / "docs/performance/experiments/mac16-steady-budget"
ARMS = ("stable-stock", "stable-mma", "long-mma", "mma-profile")


def budget(cold, delta):
    """Use measured phase durations and keep conditional budgets separate."""
    residual = reconcile(cold)
    reconcile(delta)
    require(
        cold["cached"] == 0
        and delta["prompt"] - delta["cached"] == 1024
        and cold["output"] > 0
        and delta["output"] > 1,
        "Unexpected request",
    )
    other = cold["wall_s"] - cold["prefill_s"]
    allowed = 40 - other
    n = delta["output"]
    fixed = delta["wall_s"] - delta["decode_s"]
    per = delta["decode_s"] / (n - 1)
    # With constant marginal decode cost, N / (fixed + (N-1)*per) > 30.
    crossover = None
    if per < 1 / 30:
        crossover = max(1, math.floor((fixed - per) / (1 / 30 - per)) + 1)
    return dict(
        cold_s=cold["wall_s"],
        cold_prefill_s=cold["prefill_s"],
        cold_decode_s=cold["decode_s"],
        cold_unassigned_s=residual,
        cold_prefill_share=cold["prefill_s"] / cold["wall_s"],
        prefill_limit_s=allowed,
        required_input_tok_s=cold["prompt"] / allowed if allowed > 0 else None,
        prefill_alone_exceeds_deadline=cold["prefill_s"] >= 40,
        delta_prefill_s=delta["prefill_s"],
        delta_output=n,
        delta_output_per_s=n / delta["wall_s"],
        delta_headroom_s=n / 30 - delta["wall_s"],
        minimum_output_even_with_free_decode=math.floor(delta["prefill_s"] * 30)
        + 1,
        estimated_minimum_output_at_constant_cost=crossover,
        action_tokens=cold["output"],
        action_length_impossible_at_observed_prefill=cold["output"] / 30
        <= delta["prefill_s"],
    )


def report():
    """Regrade eight zero-hit actions and eight independent 1K continuations."""
    inputs = load(STUDY / "plan.json")["inputs"]
    result = {}
    reference = None
    for name in ARMS:
        path = ROOT / inputs[name]
        receipt = path.with_name("receipt.json")
        parent = path.parents[2]
        plan = parent / "plan.json"
        review = load(parent / "review.json")
        status, _ = read_receipt(path.parent, load(plan), sha(plan))
        require(
            status == "complete"
            and parent.name == "mac16-" + name
            and review["attempts"][path.parent.name] == sha(receipt)
            and review["evidence"][inputs[name]] == sha(path),
            "Unreviewed attempt",
        )
        data = load(path)
        record = load(receipt)
        validate_primer(data)
        grade_execution(data, record)
        require(
            data["metal_sha256"] == record["inputs_sha256"]["libggml-metal.so"]
            and data["pack_sha256"] == record["inputs_sha256"]["pack"],
            "Reader mismatch",
        )
        pairs = [
            (a["kind"], a["calls"][0], b["calls"][-1])
            for a, b in zip(data["cold"], data["warm"], strict=True)
        ]
        identity = (
            data["pack_sha256"],
            data["host"],
            [
                (kind, a["input_sha256"], a["output"], b["prompt"], b["cached"])
                for kind, a, b in pairs
            ],
        )
        if reference is None:
            reference = identity, outputs(data)
        require(reference[0] == identity, "Changed request or cache boundary")
        result[name] = dict(
            matches_stock=reference[1] == outputs(data),
            tasks={kind: budget(a, b) for kind, a, b in pairs},
        )
    return dict(
        scope="Offline phase accounting, simulated 16 GiB on 96 GiB M2 Max. Shorter responses are modeled, not timed.",
        arms=result,
    )


if __name__ == "__main__":
    save(Path(sys.argv[1]), report())
