"""Audit a completed three-arm expert admission crossover without loading weights."""

import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("prefill-512", "mapped-auto", "mapped-sample")
STEPS = (
    "warmup",
    "lookup",
    "receipt",
    "followup",
    "lookup",
    "receipt",
    "followup",
    "other_key",
)


def check_order(rows, seed):
    """Check paired workload identity, bypass diagnostics and the scan budget."""
    expected = ARMS if seed == 104 else ARMS[::-1]
    if tuple(row["arm"] for row in rows) != expected:
        raise ValueError("Incomplete or reordered crossover")
    signatures = set()
    summary = {}
    for row in rows:
        calls = row["calls"]
        if not all(
            (
                row["passed"],
                row["isolated"],
                row["warmup_ok"],
                row["receipt_ok"],
                row["followup_ok"],
                row["primer"]["receipt_ok"],
                row["primer"]["followup_ok"],
            )
        ):
            raise ValueError("Unverified tool result")
        if (
            row["seed"] != seed
            or tuple(c["step"] for c in calls) != STEPS
            or calls[-1]["key"] != "B"
            or calls[-1]["cached"] != 0
            or calls[4]["cached"] <= 0
            or not all(c["stream_exact"] for c in calls)
        ):
            raise ValueError(
                "Invalid call sequence, stream or prefix isolation"
            )
        if (
            row["file_pages_before"]["resident"] != 0
            or row["memory"]["blocked"]
            or not 0 < row["memory"]["peak_bytes"] <= 12 * (1 << 30)
        ):
            raise ValueError("Invalid initial residency or memory charge")
        signatures.add(
            tuple(
                (c["input_sha256"], c["answer_sha256"], c["cached"])
                for c in calls
            )
        )
        arm = row["arm"]
        if "experts" in row:
            raise ValueError("Unexpected advisor activity on warm bypass")
        metrics = dict(
            startup_s=calls[0]["seconds"],
            peak_bytes=row["memory"]["peak_bytes"],
        )
        for name in ("seconds", "prefill_seconds", "decode_seconds"):
            metrics[name] = round(sum(c[name] for c in calls[1:-1]), 6)
        summary[arm] = metrics
        if arm == "prefill-512":
            continue
        info = row["admission"]
        if (
            info["sample"] != int(arm == "mapped-sample")
            or info["warm"] != 1
            or info["tensors"] != 120
        ):
            raise ValueError(
                "Unexpected decision or incomplete tensor coverage"
            )
        metrics["scan_us"] = info["us"]
    if len(signatures) != 1:
        raise ValueError("Request, answer or prefix mismatch")
    if (
        not 0
        < summary["mapped-sample"]["scan_us"]
        < min(50000, summary["mapped-auto"]["scan_us"])
    ):
        raise ValueError("Sampled scan failed the per-order time gate")
    return summary


def audit(path):
    """Require a successful matching receipt and both frozen execution orders."""
    data = path.read_bytes()
    receipt = json.loads(path.with_name("receipt.json").read_text())
    if (
        receipt["status"] != "complete"
        or hashlib.sha256(data).hexdigest() != receipt["case_sha256"]
    ):
        raise ValueError("Incomplete or modified measurement")
    record = json.loads(data)
    rows = record["arms"]
    if record["budget_gib"] != 12 or len(rows) != 6:
        raise ValueError("Expected six workers and a 12 GiB guard")
    return {104: check_order(rows[:3], 104), 209: check_order(rows[3:], 209)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    print(json.dumps(audit(parser.parse_args().cases), indent=2))
