"""Clock and eligibility invariants for cross-lane verifier measurements."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiments import verify_readiness as readiness  # noqa: E402


def test_overlap_uses_width_mode_and_distinct_lanes_once():
    f = readiness.Forward
    rounds = [
        f(0, 8, False, 1, 5),
        f(1, 8, False, 2, 4),
        f(2, 8, True, 2, 6),
        f(3, 8, True, 3, 4),
        f(1, 4, False, 4, 6),
    ]
    result = readiness.overlap(rounds)
    assert result == dict(
        verifier_wall_s=5,
        overlap_wall_s=4,
        matching_wall_s=2,
        matching_sync_wall_s=2,
        matching_pipeline_wall_s=1,
    )
    with pytest.raises(ValueError, match="overlapping target"):
        readiness.overlap([*rounds, f(1, 8, False, 2.5, 3)])


def test_nearby_arrivals_do_not_reuse_rounds_or_lanes():
    f = readiness.Forward
    rounds = [
        f(0, 8, False, 1, 1.0001),
        f(0, 8, False, 1.0002, 1.01),
        f(1, 8, False, 1.0003, 1.1),
        f(2, 8, False, 1.0007, 1.02),
        f(3, 4, False, 1.0004, 1.03),
    ]
    assert readiness.close_arrivals(rounds, 0.001) == dict(
        groups={3: 1}, rounds=3
    )
    assert readiness.close_arrivals(rounds, 0.00025) == dict(
        groups={2: 1}, rounds=2
    )


def test_scored_frames_require_complete_in_decode_evidence():
    row = dict(rows=8, position=3128, ready=11, result=11.5, pipeline=False)
    frame = dict(
        request_id="req1",
        output_tokens=2,
        verify_rounds=[row],
        speculative_batches=1,
        verify_trace_dropped=0,
        http_queue_lane=1,
        decode_started=10,
        decode_seconds=2,
    )
    assert len(readiness.measured_forwards([dict(request_id=None), frame])) == 1
    for change in (
        dict(verify_trace_dropped=1),
        dict(verify_rounds=None),
        dict(speculative_batches=2),
        dict(verify_rounds=[{**row, "result": 13}]),
    ):
        with pytest.raises(ValueError):
            readiness.measured_forwards([{**frame, **change}])
