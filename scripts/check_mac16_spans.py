"""Validate AX-03 graph coverage and compare trace-on with the same module off."""

import argparse
import base64
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from check_agent_32k import require, validate_arm, validate_case
from perf_journal import load, read_receipt, sha

ROW = struct.Struct("<12Q")


class Span(NamedTuple):
    """One completed graph range. Times use the Metal GPU clock in nanoseconds."""

    graph: int
    total: int
    first: int
    end: int
    tokens: int
    routed: int
    dense: int
    attention: int
    recurrent: int
    start_ns: int
    end_ns: int
    success: int


def duration(rows):
    """Merge overlapping intervals without treating multiple buffers as serial."""
    elapsed = latest = 0
    for item in sorted(rows, key=lambda row: row.start_ns):
        elapsed += max(0, item.end_ns - max(latest, item.start_ns))
        latest = max(latest, item.end_ns)
    return elapsed / 1e9


def decode(case):
    """Read bounded binary data and reject corrupt or partial records."""
    blob = base64.b64decode(case["ranges"], validate=True)
    decoder = zlib.decompressobj()
    raw = decoder.decompress(blob, 16 << 20)
    require(
        decoder.eof
        and not decoder.unused_data
        and len(raw) == case["trace_bytes"]
        and len(raw) % ROW.size == 0,
        "Invalid completion records",
    )
    return [Span(*values) for values in ROW.iter_unpack(raw)]


def summarize(rows, prompt, prefill, output=None):
    """Validate every graph before selecting those containing bulk routed work."""
    graphs = defaultdict(list)
    for item in rows:
        require(
            item.success == 1
            and 0 < item.start_ns < item.end_ns
            and 0 <= item.first < item.end <= item.total
            and sum(item[5:9]) <= item.end - item.first
            and (item.routed or not item.tokens),
            "Invalid buffer or GPU time",
        )
        graphs[item.graph].append(item)
    require(
        graphs and max(graphs) - min(graphs) + 1 == len(graphs), "Missing graph"
    )
    bulk = []
    batches = []
    tail = []
    singletons = 0
    for key in sorted(graphs):
        group = sorted(graphs[key], key=lambda row: row.first)
        cursor = 0
        for item in group:
            require(
                item.first == cursor and item.total == group[0].total,
                "Broken graph range",
            )
            cursor = item.end
        require(cursor == group[0].total, "Incomplete graph")
        width = max(row.tokens for row in group)
        require(width > 0 and width <= 2048, "Invalid graph width")
        for row in group:
            if row.routed and row.tokens != width:
                require(
                    row.end == row.total and row.tokens in (0, 1) and width > 1,
                    "Ambiguous batch width",
                )
        if width >= 128:
            require(not tail and not singletons, "Bulk graph after tail")
            batches.append(width)
            bulk.extend(group)
        elif width == 4:
            require(not tail and not singletons, "Unexpected tail")
            tail.extend(group)
        else:
            require(width == 1, "Unexpected small graph")
            singletons += 1
    require(
        sum(batches) + (4 if tail else 0) == prompt,
        "Incomplete cold token coverage",
    )
    if output is not None:
        require(
            tail and singletons == output - 1, "Missing tail or decode graph"
        )
    gpu = duration(bulk)
    require(0 < gpu <= prefill, "GPU time outside server budget")
    mixed = [r for r in bulk if sum(x > 0 for x in r[5:9]) > 1]
    return dict(
        graphs=len(graphs),
        batches=batches,
        bulk_tokens=sum(batches),
        tail_tokens=4 if tail else 0,
        tail_union_s=duration(tail),
        decode_graphs=singletons,
        buffers=len(bulk),
        mixed_buffers=len(mixed),
        mixed_union_s=duration(mixed),
        gpu_union_s=gpu,
        overlap_s=(sum(r.end_ns - r.start_ns for r in bulk) / 1e9 - gpu),
        gpu_share=gpu / prefill,
        outside_union_s=prefill - gpu,
    )


def compare(attempt):
    """Bind input metadata, hardware, task verdicts and the two paired clocks."""
    plan = attempt.parents[1] / "plan.json"
    status, _ = read_receipt(attempt, load(plan), sha(plan))
    require(status == "complete", "Incomplete attempt")
    receipt = load(attempt / "receipt.json")
    data = load(attempt / "cases.json")
    require(
        data["order"] in ("ab", "ba")
        and data["order"] == receipt["command"][-1]
        and len(data["arms"]) == 2
        and data["host"] == receipt["hardware"],
        "Wrong pair",
    )
    pairs = defaultdict(dict)
    for label, arm in zip(data["order"], data["arms"], strict=True):
        active = arm["startup"]["active"]
        require(
            arm["tier"] == 16
            and arm["control"] is (label == "a")
            and arm["module_sha256"] == receipt["inputs_sha256"]["module"]
            and active["prompt_microbatch"] == 2048
            and active["compact_prefill"]
            and active["ple_cache_mib"] == 64
            and active["recurrent_checkpoints"] == 2,
            "Profile or module changed",
        )
        for case in validate_arm(arm, data["host"]):
            stats = validate_case(case)
            first = case["calls"][0]
            require(
                first["cached"] == 0 and first["prefill_s"] > 0,
                "Expected cold prompt",
            )
            spans = decode(case)
            require(bool(spans) == (label == "b"), "Unexpected trace state")
            pairs[case["kind"]][label] = dict(
                prefill_s=first["prefill_s"],
                wall_s=stats["wall_s"],
                prompt=first["prompt"],
                output=stats["tokens"],
                trace=summarize(
                    spans, first["prompt"], first["prefill_s"], first["output"]
                )
                if spans
                else None,
            )
    for pair in pairs.values():
        a, b = pair["a"], pair["b"]
        require(
            a["prompt"] == b["prompt"] and a["output"] == b["output"],
            "Task lengths changed",
        )
        pair["prefill_delta"] = b["prefill_s"] / a["prefill_s"] - 1
        pair["wall_delta"] = b["wall_s"] / a["wall_s"] - 1
    accepted = all(
        max(abs(r["prefill_delta"]), abs(r["wall_delta"])) <= 0.05
        for r in pairs.values()
    )
    if data["order"] == "ab":
        # The original plan required full coverage from the bulk graphs alone.
        accepted &= all(
            r["b"]["trace"]["bulk_tokens"] == r["b"]["prompt"]
            for r in pairs.values()
        )
    return dict(
        tasks=pairs,
        accepted=accepted,
        prioritize_gpu=accepted
        and all(r["b"]["trace"]["gpu_share"] >= 0.8 for r in pairs.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    print(
        json.dumps(
            compare(parser.parse_args().attempt), indent=2, allow_nan=False
        )
    )
