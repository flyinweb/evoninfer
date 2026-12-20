"""Exercise strict timing boundaries and replay all preconditioned tasks."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import analyze_mac16_steady

    return analyze_mac16_steady


def test_regrade_every_task(study):
    (path,) = (study.STUDY / "attempts").iterdir()
    report = study.report()
    assert report == study.load(path / "cases.json")
    assert len(report["arms"]) == 4
    for arm in report["arms"].values():
        a, b = arm["tasks"].values()
        assert a["action_length_impossible_at_observed_prefill"]
        assert not b["action_length_impossible_at_observed_prefill"]
        for task in (a, b):
            assert task["prefill_alone_exceeds_deadline"]
            assert task["delta_headroom_s"] > 0


def test_strict_duration_and_impossible_cost(study):
    cold = dict(
        prompt=27703, cached=0, output=30, wall_s=41, prefill_s=40, decode_s=1
    )
    delta = dict(
        prompt=28611,
        cached=27587,
        output=301,
        wall_s=11,
        prefill_s=1,
        decode_s=10,
    )
    result = study.budget(cold, delta)
    assert result["action_length_impossible_at_observed_prefill"]
    assert result["minimum_output_even_with_free_decode"] == 31
    assert result["estimated_minimum_output_at_constant_cost"] is None
    assert result["prefill_limit_s"] == 39
    assert result["prefill_alone_exceeds_deadline"]
    for bad in [dict(cached=1), dict(decode_s=2), dict(wall_s=float("nan"))]:
        with pytest.raises(ValueError):
            study.budget(dict(cold, **bad), delta)
    with pytest.raises(ValueError):
        study.budget(cold, dict(delta, cached=27586))
