"""Check client causality and maximum work reduction in the scheduling model."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure_m2_dynamic_batches import replay  # noqa: E402


def test_four_lanes_obey_client_feedback_and_the_first_uncached_root():
    jobs = [
        [dict(id=(ticket, turn), prefill=1, decode=1) for turn in range(2)]
        for ticket in range(8)
    ]
    serial, _ = replay(jobs, 2, lanes=1, rate=1, lag_ms=0, wait_ms=0)
    batched, groups = replay(jobs, 2, lanes=4, rate=4, lag_ms=2, wait_ms=2)
    assert serial == 32
    assert groups[0]["requests"] == [(2, 0)]
    assert batched < serial
    times = {
        r: (g["start_s"], g["end_s"]) for g in groups for r in g["requests"]
    }
    assert len(times) == 16
    for i in range(8):
        assert times[i, 1][0] >= times[i, 0][1] + 0.002
    for group in groups:
        assert len(group["requests"]) <= 4
        assert group["end_s"] == pytest.approx(group["start_s"] + 2)
        n_started = sum(times[i, 0][0] <= group["start_s"] for i in range(8))
        n_finished = sum(times[i, 1][1] <= group["start_s"] for i in range(8))
        assert n_started - n_finished <= 4
