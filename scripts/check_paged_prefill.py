"""Audit complete Qwen4 agent cohorts including cold launches and restarts."""

import argparse
import json
import math
from pathlib import Path

from perf_journal import ROOT, STUDIES, load, read_receipt, run, sha


def require(condition, reason):
    """Keep audit failures active under optimized Python."""
    if not condition:
        raise ValueError(reason)


def score(rows, arms, *, fresh):
    """Refuse missing tickets, unlike requests and incomplete output streams."""
    expected = [
        (arm, seed)
        for seed, order in ((104, arms), (209, arms[::-1]))
        for arm in order
    ]
    require(
        [(r["arm"], r["seed"]) for r in rows] == expected,
        "Unexpected crossover order",
    )
    scores = {}
    signatures = {}
    for row in rows:
        arm, seed = row["arm"], row["seed"]
        memory = row["memory"]
        require(
            row["passed"]
            and row["isolated"]
            and row["workers"] == 2
            and not row.get("metal_gate"),
            "Incomplete run or unexpected worker configuration",
        )
        require(
            row["microbatch"] == 512
            and row["batch"] == 512
            and "Splash PLE 64 MiB" in row["kernel"],
            "Wrong reader profile",
        )
        require(
            not memory["blocked"]
            and 0 < memory["peak_bytes"] <= memory["limit_bytes"] == 12 << 30,
            "Worker budget exceeded or changed",
        )
        if fresh:
            require(
                row["file_pages_before"]["resident"] == 0,
                "Model pages already present",
            )
        require(
            row["grades"] == [dict(receipt_ok=True, followup_ok=True)] * 12,
            "Missing or incorrect tickets",
        )
        calls = row["calls"]
        require(
            [c["step"] for c in calls]
            == ["lookup", "receipt", "followup"] * 12 + ["other_key"],
            "Unexpected turn sequence",
        )
        signature = [(c["input_sha256"], c["answer_sha256"]) for c in calls]
        require(
            signatures.setdefault(seed, signature) == signature,
            "Input or normalized answer changed",
        )
        require(
            len({c["input_sha256"] for c in calls[:-1:3]}) == 12
            and signature[-1] == signature[-2],
            "Repeated ticket or unmatched isolation replay",
        )
        require(
            calls[0]["cached"] == calls[-1]["cached"] == 0
            and calls[-1]["key"] == "B",
            "Missing cold start or key isolation",
        )
        require(
            all(
                c["stream_exact"]
                and c["seconds"] > 0
                and c["finish"]
                == ("tool_calls" if c["step"] == "lookup" else "stop")
                for c in calls
            ),
            "Incomplete tool or stream",
        )
        calls = calls[:-1]
        require(
            all(c["key"] == "A" and c["output_tokens"] > 0 for c in calls),
            "Invalid caller or output",
        )
        if arm == "prefix-compact":
            require(
                calls[0]["advised_bytes"] > 0 and any(row["compact"].values()),
                "Missing compact execution",
            )
        restored = calls[18]["cached"]
        if arm == "prefill-512":
            require(restored == 0, "Control reused a restart checkpoint")
        else:
            stats = row["prefix"]
            require(
                stats["writes"] == stats["reads"] == 1
                and not stats["failures"]
                and stats["write_bytes"] == stats["read_bytes"] > 0
                and restored >= 512,
                "Missing private checkpoint",
            )
        wall = row["elapsed"]
        require(
            math.isfinite(wall)
            and wall + 0.0002 >= sum(c["seconds"] for c in calls),
            "Wall time omits work",
        )
        n = sum(c["output_tokens"] for c in calls)
        totals = scores.setdefault(
            arm, dict(tokens=0, seconds=0, prefill_seconds=0, seeds={})
        )
        totals["tokens"] += n
        totals["seconds"] += wall
        totals["prefill_seconds"] += sum(c["prefill_seconds"] for c in calls)
        totals["seeds"][seed] = dict(
            tok_s=n / wall,
            seconds=wall,
            first=calls[0]["seconds"],
            restart=calls[18]["seconds"],
            restored=restored,
            peak_gib=memory["peak_bytes"] / 2**30,
        )
    for result in scores.values():
        result["tok_s"] = result["tokens"] / result["seconds"]
    return scores


def physical_16(hardware):
    """Fail closed when host memory or a hardware Metal GPU is unknown."""
    return (
        hardware.get("ram_bytes") == 16 << 30
        and hardware.get("arch") == "arm64"
        and (hardware.get("gpu_cores") or 0) > 0
        and hardware.get("os", "").startswith("macOS ")
        and hardware.get("chip", "").startswith("Apple M")
    )


def measure_physical():
    """Run only the registered cold-map workload on the intended hardware."""
    from evoninfer import hardware, memory

    require(
        physical_16(hardware.identity()),
        "This study requires a 16 GiB Apple silicon Mac with a detected GPU",
    )
    require(memory.pressure() == 1, "Wait for normal system memory pressure")
    study = ROOT / STUDIES / "qwen-prefill-physical-16"
    attempts = study / "attempts"
    before = set(attempts.glob("*"))
    require(
        run(ROOT, study) == 0, "Measurement failed. Review the retained attempt"
    )
    new = set(attempts.glob("*")) - before
    require(len(new) == 1, "Expected exactly one new measurement")
    return new.pop()


def audit(attempt):
    """Separate a measured source result from a physical 16 GiB qualification."""
    path = attempt.parent.parent / "plan.json"
    plan = load(path)
    status, digest = read_receipt(attempt, plan, sha(path))
    require(
        status == "complete" and digest, "Incomplete or untracked measurement"
    )
    data = load(attempt / "cases.json")
    hardware = load(attempt / "receipt.json")["hardware"]
    require(
        data["variant"] == "GGUF UD-IQ1_S" and data["budget_gib"] == 12,
        "Unexpected model or budget",
    )
    command = plan["command"]
    arms = command[command.index("--arms") + 1].split(",")
    require(
        arms
        in (
            ["prefill-512", "prefix-only", "prefix-tail"],
            ["prefill-512", "prefix-tail"],
            ["prefill-512", "prefix-tail", "prefix-compact"],
        ),
        "Missing matched controls",
    )
    fresh = "--fresh-maps" in command
    scores = score(data["arms"], arms, fresh=fresh)
    candidate = scores[arms[-1]]
    target = all(
        entry["tok_s"] >= 30
        and all(
            entry["seconds"] < scores[a]["seeds"][seed]["seconds"]
            for a in arms[:-1]
        )
        for seed, entry in candidate["seeds"].items()
    ) and all(
        candidate["prefill_seconds"] < scores[a]["prefill_seconds"]
        for a in arms[:-1]
    )
    return dict(
        hardware=hardware,
        fresh_maps=fresh,
        arms=scores,
        matched_target=target,
        physical_16_gib_target=target and physical_16(hardware),
    )


def main():
    """Print all arms even when the requested performance threshold fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path, nargs="?")
    parser.add_argument("--measure-physical-16", action="store_true")
    parser.add_argument("--require-physical-16", action="store_true")
    args = parser.parse_args()
    if bool(args.attempt) == args.measure_physical_16:
        parser.error("Supply an attempt directory or --measure-physical-16")
    try:
        report = audit(
            measure_physical() if args.measure_physical_16 else args.attempt
        )
    except (KeyError, IndexError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Invalid evidence: {error}\n")
    print(json.dumps(report, indent=2))
    if (args.require_physical_16 or args.measure_physical_16) and not report[
        "physical_16_gib_target"
    ]:
        parser.exit(1, "The 16 GiB Mac target has not been demonstrated.\n")


if __name__ == "__main__":
    main()
