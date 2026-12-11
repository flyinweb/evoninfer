"""Exercise failures that a passing tool grade or an equal greedy token conceals."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_m2_tool_trajectory as gate  # noqa: E402


def load(study, attempt):
    path = (
        ROOT
        / "docs/performance/experiments"
        / study
        / "attempts"
        / attempt
        / "cases.json"
    )
    return json.loads(path.read_bytes())


@pytest.fixture
def proof():
    return (
        load("m2max-bounded-tool-readback", "20261211T000241Z-0584859c"),
        load("m2max-bounded-short-state", "20261210T235900Z-6244c2f5"),
        json.loads(gate.CONTROL.read_bytes()),
    )


def test_real_tool_oracle_requires_every_repeated_score(proof):
    gate.check(*proof)
    next(r for r in proof[0]["runs"] if not r["empty"])[
        "final_scores_sha256"
    ] = "c" * 64
    with pytest.raises(ValueError, match="vocabulary"):
        gate.check(*proof)


def test_successful_replay_must_use_the_actual_native_verifier(proof):
    proof[0]["unmodified_replays"][0]["native_frames"][1][
        "bounded_verifies"
    ] = 0
    with pytest.raises(ValueError, match="bounded path"):
        gate.check(*proof)


def test_repeated_greedy_ids_do_not_establish_score_parity(proof):
    source = next(r for r in proof[0]["runs"] if not r["empty"])
    source["score_difference"]["prefill"]["changed_scores"] = 1
    with pytest.raises(ValueError, match="prefill vocabulary"):
        gate.check(*proof)


def test_every_completed_service_call_requires_a_distinct_native_trace():
    from measure_m2_bounded_service import bind_frames

    cases = load("m2max-bounded-verify-agent", "20261211T001009Z-e30ddb65")
    arm = cases["arms"][0]
    original = arm["measured_frame_totals"].copy()
    bind_frames(arm)
    assert original == arm["measured_frame_totals"]
    arm["trial"]["cases"][0]["requests"][0]["traced"] = False
    with pytest.raises(ValueError, match="distinct trace"):
        bind_frames(arm)
