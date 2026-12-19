"""Replay the independent capture contract without making model requests."""

import copy
from pathlib import Path

import pytest


@pytest.fixture
def match(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mma_match

    return check_mma_match


@pytest.fixture
def data(match):
    study = match.ROOT / "docs/performance/experiments/mac16-core-mma"
    return match.load(next(study.glob("attempts/*/cases.json")))


def test_historical_gap_is_not_filled(match, data):
    match.grade_capture(data)
    original = match.load(match.REFERENCE / "cases.json")
    gaps = match.trace_comparison(original, data)
    assert len(gaps["stream_unavailable"]) == 6
    assert not gaps["field_mismatches"]
    with pytest.raises(KeyError):
        match.grade_capture(original)


@pytest.mark.parametrize(
    "step,field,value",
    [
        (0, "text", None),
        (0, "done", False),
        (0, "tool", "other"),
        (0, "arguments", {"ticket": True}),
        (1, "input_sha256", "wrong"),
        (1, "text", '{"status":"failed"}'),
        (2, "input_sha256", "wrong"),
        (2, "parts", [{}]),
        (2, "text", "corrected answer"),
    ],
)
def test_incomplete_or_rewritten_capture_is_rejected(
    match, data, step, field, value
):
    data["cold"][0]["calls"][step][field] = value
    with pytest.raises(ValueError):
        match.grade_capture(data)


def test_reject_duplicate_argument_or_unbound_id(match, data):
    part = data["cold"][0]["calls"][0]["parts"][0]
    part["id"] = "another-id"
    with pytest.raises(ValueError, match="Unbound tool receipt"):
        match.grade_capture(data)
    part["function"]["arguments"] = '{"ticket":"other","ticket":"CI-94217"}'
    with pytest.raises(ValueError, match="Duplicate"):
        match.grade_capture(data)


def test_argument_whitespace_survives_comparison(match, data):
    changed = copy.deepcopy(data)
    changed["cold"][0]["calls"][0]["parts"][0]["function"]["arguments"] += " "
    diff = match.trace_comparison(data, changed)
    assert diff["stream_mismatches"] == ["cold/agent/action"]
    assert diff["field_mismatches"] == []


def test_reference_only_cannot_pass(match, data, monkeypatch):
    receipt = match.load(
        next(
            (match.ROOT / "docs/performance/experiments/mac16-core-mma").glob(
                "attempts/*/receipt.json"
            )
        )
    )
    speed = match.grade_execution(data, receipt)
    monkeypatch.setattr(
        match, "read_arm", lambda path, control: (data, receipt, speed)
    )
    path = Path("example")
    result = match.compare([path])
    assert not result["capture_complete"]
    assert not result["measured_checks_pass"]
    assert not result["untrimmed_stream_verified"]
    assert not result["product_qualified"]
    with pytest.raises(ValueError, match="Reused"):
        match.compare([path, path])
