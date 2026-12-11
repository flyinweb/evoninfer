"""Analyze observed speculative target forwards on independent HTTP lanes."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby


@dataclass(frozen=True)
class Forward:
    """One native verifier interval on a single conversation lane."""

    lane: int
    rows: int
    pipeline: bool
    ready: float
    result: float

    @property
    def signature(self):
        return self.rows, self.pipeline


def measured_forwards(frames):
    """Join each measured forward to the enclosing decode and native batch count."""
    found = []
    for frame in frames:
        if not frame["request_id"] or not frame["output_tokens"]:
            continue
        rounds = frame["verify_rounds"]
        if (
            not isinstance(rounds, list)
            or len(rounds) != frame["speculative_batches"]
            or frame["verify_trace_dropped"] != 0
        ):
            raise ValueError("Incomplete verifier trace for a scored request")
        previous = frame["decode_started"]
        finish = previous + frame["decode_seconds"]
        lane = frame["http_queue_lane"]
        for row in rounds:
            start, end = row["ready"], row["result"]
            if not (
                isinstance(lane, int)
                and 0 <= lane < 4
                and type(row["pipeline"]) is bool
                and row["rows"] > 0
                and row["position"] >= 0
                and math.isfinite(start)
                and math.isfinite(end)
                and previous <= start < end <= finish + 1e-6
            ):
                raise ValueError(
                    "Verifier clocks or state lie outside the native decode"
                )
            found.append(
                Forward(lane, row["rows"], row["pipeline"], start, end)
            )
            previous = end
    if not found:
        raise ValueError("No measured DFlash2 target forwards")
    return sorted(found, key=lambda r: r.ready)


def overlap(forwards):
    """Count wall time once across overlapping intervals and eligible signatures."""
    events = []
    for f in forwards:
        events.extend(((f.ready, 1, f), (f.result, 0, f)))
    events.sort(key=lambda e: e[:2])
    active = {}
    last = events[0][0]
    total = any_overlap = matching = sync = pipeline = 0.0
    for at, entering, f in events:
        elapsed = at - last
        if active:
            total += elapsed
        if len(active) >= 2:
            any_overlap += elapsed
            counts = Counter(r.signature for r in active.values())
            modes = {mode for (_, mode), count in counts.items() if count >= 2}
            if modes:
                matching += elapsed
            if False in modes:
                sync += elapsed
            if True in modes:
                pipeline += elapsed
        if entering:
            if f.lane in active:
                raise ValueError("A lane reports overlapping target forwards")
            active[f.lane] = f
        elif active.pop(f.lane, None) != f:
            raise ValueError("Verifier interval lacks a matching start")
        last = at
    return dict(
        verifier_wall_s=total,
        overlap_wall_s=any_overlap,
        matching_wall_s=matching,
        matching_sync_wall_s=sync,
        matching_pipeline_wall_s=pipeline,
    )


def close_arrivals(forwards, window_s):
    """Greedily count disjoint equal-width arrivals from distinct lanes."""
    by_signature = defaultdict(list)
    for forward in sorted(forwards, key=lambda r: r.ready):
        by_signature[forward.signature].append(forward)
    sizes = Counter()
    for members in by_signature.values():
        used = set()
        for i, first in enumerate(members):
            if i in used:
                continue
            lanes = {first.lane}
            for j in range(i + 1, len(members)):
                other = members[j]
                if other.ready - first.ready > window_s:
                    break
                if j not in used and other.lane not in lanes:
                    used.add(j)
                    lanes.add(other.lane)
            if len(lanes) > 1:
                sizes[len(lanes)] += 1
    return dict(
        groups=dict(sorted(sizes.items())),
        rounds=sum(k * v for k, v in sizes.items()),
    )


def summarize(frames):
    """Describe observed overlap, readiness skew and the first cold decode."""
    forwards = measured_forwards(frames)
    measured = [f for f in frames if f["request_id"] and f["output_tokens"]]
    widths = []
    for signature, members in groupby(
        sorted(forwards, key=lambda r: r.signature), key=lambda r: r.signature
    ):
        items = list(members)
        widths.append(
            dict(
                rows=signature[0],
                pipeline=signature[1],
                rounds=len(items),
                sum_host_s=sum(f.result - f.ready for f in items),
            )
        )
    return dict(
        rounds=len(forwards),
        widths=widths,
        first_decode_s=min(f["decode_started"] for f in measured)
        - min(f["sent"] for f in measured),
        arrivals={
            str(ms): close_arrivals(forwards, ms / 1000) for ms in (0.25, 1, 5)
        },
        **overlap(forwards),
    )
