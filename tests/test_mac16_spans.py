"""AX-03 must not turn missing or overlapping buffers into apparent GPU cost."""

import base64
import zlib
from pathlib import Path

import pytest


@pytest.fixture
def spans(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mac16_spans

    return check_mac16_spans


def ranges(spans):
    """Two overlapping ranges, one mixed, and a small decode graph."""
    return [
        spans.Span(4, 5, 2, 5, 0, 0, 1, 1, 0, 20, 35, 1),
        spans.Span(4, 5, 0, 2, 2048, 1, 0, 0, 0, 10, 30, 1),
        spans.Span(5, 1, 0, 1, 1, 1, 0, 0, 0, 45, 60, 1),
    ]


def test_merge_overlaps_and_ignore_decode(spans):
    records = ranges(spans)
    raw = b"".join(spans.ROW.pack(*row) for row in records)
    case = dict(
        ranges=base64.b64encode(zlib.compress(raw)), trace_bytes=len(raw)
    )
    assert spans.decode(case) == records
    data = spans.summarize(records, 2048, 40e-9)
    assert data["gpu_union_s"] == pytest.approx(25e-9)
    assert data["mixed_union_s"] == pytest.approx(15e-9)
    assert data["overlap_s"] == pytest.approx(10e-9)
    assert data["buffers"] == 2
    assert data["batches"] == [2048]


@pytest.mark.parametrize(
    "mutation",
    [
        {"first": 1},
        {"end": 4},
        {"graph": 7},
        {"success": 0},
        {"start_ns": 35},
        {"start_ns": 0},
        {"total": 6},
        {"dense": 4},
        {"tokens": 256, "routed": 1},
    ],
)
def test_reject_gaps_overlaps_and_invalid_clocks(spans, mutation):
    records = ranges(spans)
    records[0] = records[0]._replace(**mutation)
    with pytest.raises(ValueError):
        spans.summarize(records, 2048, 40e-9)


def test_reject_partial_trace_or_prompt(spans):
    with pytest.raises(ValueError, match="Invalid completion"):
        spans.decode(
            dict(
                ranges=base64.b64encode(zlib.compress(b"short")), trace_bytes=5
            )
        )
    with pytest.raises(ValueError, match="token coverage"):
        spans.summarize(ranges(spans), 2100, 40e-9)
    with pytest.raises(ValueError, match="budget"):
        spans.summarize(ranges(spans), 2048, 20e-9)


def test_keep_checkpoint_tail_outside_bulk_clock(spans):
    bulk = spans.Span(1, 2, 0, 1, 2048, 1, 0, 0, 0, 1, 11, 1)
    last = bulk._replace(first=1, end=2, tokens=0, start_ns=11, end_ns=21)
    tail = bulk._replace(graph=2, tokens=4, start_ns=21, end_ns=24)
    end = last._replace(graph=2, tokens=1, start_ns=24, end_ns=26)
    decode = end._replace(graph=3, first=0, start_ns=26, end_ns=28)
    records = [end, last, tail, bulk, decode]
    result = spans.summarize(records, 2052, 30e-9, 2)
    assert result["bulk_tokens"] == 2048 and result["tail_tokens"] == 4
    assert result["gpu_union_s"] == pytest.approx(20e-9)
    assert result["tail_union_s"] == pytest.approx(5e-9)
    with pytest.raises(ValueError, match="decode graph"):
        spans.summarize(records, 2052, 30e-9, 3)
    with pytest.raises(ValueError, match="Ambiguous"):
        spans.summarize([last._replace(tokens=8), bulk], 2048, 30e-9)


def test_recheck_both_orders_without_replacing_forward_verdict(spans):
    """Detect drift in clock aggregation and the original strict bulk gate."""
    root = Path(__file__).resolve().parents[1] / "docs/performance/experiments"
    for suffix, name, accepted in (
        ("", "20261219T062832Z-46ecef19", False),
        ("-reverse", "20261219T063333Z-f4116803", True),
    ):
        attempt = root / ("mac16-metal-spans" + suffix) / "attempts" / name
        result = spans.compare(attempt)
        assert result["accepted"] is accepted
        for task in result["tasks"].values():
            trace = task["b"]["trace"]
            assert (
                trace["bulk_tokens"] + trace["tail_tokens"]
                == task["a"]["prompt"]
            )
            assert trace["buffers"] == trace["mixed_buffers"] == 315
