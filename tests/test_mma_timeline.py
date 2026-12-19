"""AX-03. Fault injection for isolated command buffer and reader telemetry."""

import base64
import zlib
from pathlib import Path

import pytest


@pytest.fixture
def timeline(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mma_timeline

    return check_mma_timeline


def sample(timeline):
    # The second buffer's full ready interval is hidden under the first.
    # The third exposes 5 ns. The four-token tail and decode are separate.
    first = timeline.Span(1, 3, 0, 1, 2048, 1, 0, 0, 0, 10, 20, 1)
    second = first._replace(first=1, end=2, start_ns=20, end_ns=30)
    third = first._replace(first=2, end=3, start_ns=35, end_ns=40)
    tail = first._replace(graph=2, total=1, tokens=4, start_ns=43, end_ns=44)
    decode = tail._replace(graph=3, tokens=1, start_ns=45, end_ns=48)
    raw = b"".join(
        timeline.RECORD.pack(*r, t)
        for r, t in (
            (second, 11),
            (first, 7),
            (third, 24),
            (tail, 42),
            (decode, 45),
        )
    )
    return dict(
        ranges=base64.b64encode(zlib.compress(raw)).decode(),
        trace_bytes=len(raw),
        cached=0,
        prompt=2052,
        output=2,
        prefill_s=39e-9,
        io=dict(read_bytes=8192, written_bytes=0, pageins=2),
    )


def test_overlapping_waits_exclude_hidden_cost(timeline):
    profile = timeline.profile(sample(timeline))
    assert profile["gpu_s"] == pytest.approx(25e-9, abs=1e-14)
    assert profile["exposed_ready_s"] == pytest.approx(8e-9, abs=1e-14)
    assert profile["remaining_s"] == pytest.approx(6e-9, abs=1e-14)
    assert profile["batch_gpu_s"] == [25e-9]
    assert profile["request_io"]["read_bytes"] == 8192


@pytest.mark.parametrize(
    "key,value",
    [
        ("trace_bytes", 0),
        ("cached", 1),
        ("output", 3),
        ("prompt", 2048),
        ("prefill_s", 32e-9),
        ("io", {}),
        ("io", {"pageins": -1, "read_bytes": 0, "written_bytes": 0}),
    ],
)
def test_bounds_and_counters(timeline, key, value):
    with pytest.raises(ValueError):
        timeline.profile(dict(sample(timeline), **{key: value}))


def test_late_enqueue_or_trailing_data(timeline):
    row = sample(timeline)
    raw = zlib.decompress(base64.b64decode(row["ranges"]))
    invalid = bytearray(raw)
    invalid[timeline.RECORD.size - 8 : timeline.RECORD.size] = (21).to_bytes(
        8, "little"
    )
    for data in (
        zlib.compress(invalid),
        zlib.compress(raw) + b"extra",
        zlib.compress(raw[:-1]),
    ):
        with pytest.raises(ValueError):
            timeline.decode(dict(row, ranges=base64.b64encode(data)))


def test_no_timing_hook_in_distribution(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import build_mma_timeline as builder

    assert (
        builder.FOLDER != builder.build.ROOT / ".build/release08/guarded/llama"
    )
    source = builder.OVERLAY.read_text()
    assert "CLOCK_UPTIME_RAW" in builder.instrument(source)
    with pytest.raises(ValueError):
        builder.instrument(source + source)
    assert (
        "EVON_GRAPH_TRACE"
        not in (builder.build.OVERLAY / "frozen-mma.patch").read_text()
    )
