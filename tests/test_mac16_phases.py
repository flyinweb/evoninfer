"""Exercise critical-path accounting independently of model execution."""

from pathlib import Path

import pytest


@pytest.fixture
def phases(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import analyze_mac16_phases

    return analyze_mac16_phases


def test_budget_uses_actual_output_and_blocks_infeasible_cases(phases):
    result = phases.cold_budget(40, 1.5, 28000, 60)
    assert result["required_cold_speedup"] == 80
    assert result["required_input_tok_s"] == 56000
    for other in (2, 2.2):
        result = phases.cold_budget(40, other, 28000, 60)
        assert result["cold_budget_s"] <= 0
        assert result["required_cold_speedup"] is None
        assert result["required_input_tok_s"] is None


@pytest.mark.parametrize(
    "value", [None, True, 0, -1, float("nan"), float("inf"), 2]
)
def test_bad_clocks_never_become_a_speedup(phases, value):
    with pytest.raises(ValueError):
        phases.reconcile({"prefill_s": value, "decode_s": 0.5, "wall_s": 2})


def test_reject_cache_contamination_or_ungraded_output(phases):
    path = phases.load(phases.STUDY / "plan.json")["inputs"]["mixed-control"]
    case = phases.load(phases.ROOT / path)["long"][0]
    case["calls"][0]["cached"] = 1
    with pytest.raises(ValueError, match="cold action"):
        phases.analyze(case)
    case["calls"][0]["cached"] = 0
    case["calls"][2]["answer"] = "stale receipt"
    with pytest.raises(ValueError, match="incorrect receipt"):
        phases.analyze(case)
