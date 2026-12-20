"""Match AX-03 cold graphs by workload and position before ranking families."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from check_agent_32k import require, validate_arm, validate_case
from check_mac16_spans import decode, summarize
from perf_journal import load, read_receipt, sha

FAMILIES = ("routed", "dense", "attention", "recurrent")


def classify(row):
    """Assign one measured range at most once. Do not charge inactive tails."""
    present = [name for name in FAMILIES if getattr(row, name)]
    if not present:
        return "other"
    if len(present) > 1 or (row.routed and row.tokens != 2048):
        return "mixed"
    return present[0]


def partition(group):
    """Quarantine simultaneous GPU time for diagnostics. Any overlap fails the gate."""
    events = []
    for i, r in enumerate(group):
        events.extend(((r.start_ns, 1, i), (r.end_ns, -1, i)))
    times = dict.fromkeys((*FAMILIES, "mixed", "other", "gaps", "overlap"), 0)
    active = set()
    events.sort()
    previous = events[0][0]
    for now, change, i in events:
        if now > previous:
            if len(active) == 1:
                name = classify(group[next(iter(active))])
            else:
                name = "overlap" if active else "gaps"
            times[name] += now - previous
        if change == 1:
            active.add(i)
        else:
            active.remove(i)
        previous = now
    return {k: v / 1e9 for k, v in times.items()}


def batch(group, split):
    """Reject incomplete, misassigned or overlapping full prompt graphs."""
    counts = tuple(sum(getattr(r, f) for r in group) for f in FAMILIES)
    require(
        counts == (120, 516, 10, 30)
        and sum(r.routed for r in group if r.tokens == 2048) == 117,
        "Missing projection or graph family",
    )
    require(
        (len(group) > 21 if split else len(group) == 21)
        and all(
            (classify(r) == "routed") == split
            for r in group
            if r.tokens == 2048
        ),
        "Unexpected split schedule",
    )
    times = partition(group)
    envelope = (
        max(r.end_ns for r in group) - min(r.start_ns for r in group)
    ) / 1e9
    return dict(
        split=split, commands=len(group), envelope_s=envelope, times_s=times
    )


def analyze(case, inverted):
    """Validate the original action, receipt, recall and full token coverage."""
    stats = validate_case(case)
    first = case["calls"][0]
    require(first["cached"] == 0, "Expected cold prompt")
    rows = decode(case)
    coverage = summarize(
        rows, first["prompt"], first["prefill_s"], first["output"]
    )
    groups = defaultdict(list)
    for row in rows:
        groups[row.graph].append(row)
    samples = []
    for key in sorted(groups):
        group = groups[key]
        if max(r.tokens for r in group) != 2048:
            continue
        split = (
            (len(samples) % 4 in (1, 2)) ^ (case["kind"] == "code") ^ inverted
        )
        samples.append(batch(group, split))
    require(len(samples) == 12, "Missing full graphs")
    return dict(
        **stats,
        prefill_s=first["prefill_s"],
        coverage=coverage,
        samples=samples,
    )


def paired(first, second):
    """Aggregate paired durations, preserving opposite order effects."""
    pairs = []
    for i, (a, b) in enumerate(zip(first, second, strict=True), 1):
        require(a["split"] != b["split"], "Unmatched graph position")
        probe, base = (a, b) if a["split"] else (b, a)
        pairs.append(
            dict(
                position=i,
                split_first=a["split"],
                split_s=probe["envelope_s"],
                ordinary_s=base["envelope_s"],
                times_s=probe["times_s"],
            )
        )
    require(
        len(pairs) == 12 and sum(p["split_first"] for p in pairs) == 6,
        "Unbalanced order",
    )

    def delta(rows):
        return (
            sum(p["split_s"] for p in rows) / sum(p["ordinary_s"] for p in rows)
            - 1
        )

    deltas = dict(
        pooled=delta(pairs),
        split_first=delta([p for p in pairs if p["split_first"]]),
        ordinary_first=delta([p for p in pairs if not p["split_first"]]),
    )
    elapsed = sum(p["split_s"] for p in pairs)
    shares = {
        f: sum(p["times_s"][f] for p in pairs) / elapsed
        for f in pairs[0]["times_s"]
    }
    leader = max(FAMILIES, key=shares.get)
    overlap = sum(row["times_s"]["overlap"] for row in first + second)
    eligible = (
        overlap == 0
        and shares[leader] >= 0.4
        and all(abs(v) <= 0.05 for v in deltas.values())
    )
    return dict(
        pairs=pairs,
        overlap_s=overlap,
        deltas=deltas,
        shares=shares,
        eligible=leader if eligible else None,
    )


def check(attempt):
    """Bind both schedules to the same private module and pinned task inputs."""
    plan = attempt.parents[1] / "plan.json"
    status, _ = read_receipt(attempt, load(plan), sha(plan))
    require(status == "complete", "Incomplete attempt")
    receipt = load(attempt / "receipt.json")
    data = load(attempt / "cases.json")
    require(
        data["host"] == receipt["hardware"] and len(data["arms"]) == 2,
        "Wrong pair",
    )
    tasks = defaultdict(list)
    for inverted, arm in zip((False, True), data["arms"], strict=True):
        active = arm["startup"]["active"]
        require(
            arm["module_sha256"] == receipt["inputs_sha256"]["module"]
            and arm["tier"] == 16
            and arm["inverted"] is inverted
            and arm["control"] is False
            and active["prompt_microbatch"] == 2048
            and active["compact_prefill"]
            and active["ple_cache_mib"] == 64
            and active["recurrent_checkpoints"] == 2,
            "Reader or order changed",
        )
        for case in validate_arm(arm, data["host"]):
            tasks[case["kind"]].append(analyze(case, inverted))
    reports = {}
    for kind, (a, b) in tasks.items():
        require(
            a["coverage"]["batches"] == b["coverage"]["batches"],
            "Different prefix positions",
        )
        reports[kind] = paired(a["samples"], b["samples"])
    leaders = {r["eligible"] for r in reports.values()}
    # Include partial, tail and decode graphs in the integrity veto as well.
    if any(
        partition(decode(case))["overlap"]
        for arm in data["arms"]
        for case in arm["cases"]
    ):
        leaders = {None}
    return dict(
        arms=tasks,
        tasks=reports,
        prioritize=leaders.pop() if len(leaders) == 1 else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    print(
        json.dumps(
            check(parser.parse_args().attempt), indent=2, allow_nan=False
        )
    )
