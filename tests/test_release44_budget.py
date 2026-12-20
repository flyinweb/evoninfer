"""Guard the distinction between a latency budget and measured GPU time."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_release44_budget import report, split  # noqa: E402


def test_budget_preserves_both_uncached_attempts():
    first, second = report().values()
    assert first["code"]["prefill_budget_s"] == pytest.approx(42.55127)
    assert first["code"]["unattributed_s"] == pytest.approx(0.02982942)
    assert first["code"]["required_prefill_fraction"] == pytest.approx(
        0.04472, abs=1e-5
    )
    for case in (first["agent"], second["agent"], second["code"]):
        assert case["required_prefill_saving_s"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(cached=2),
        dict(prefill_s=9.1),
        dict(done=False),
        dict(wall_s=float("nan")),
        dict(step="receipt"),
        dict(finish="length"),
    ],
)
def test_budget_rejects_ineligible_requests(bad):
    call = dict(
        cached=0,
        done=True,
        step="action",
        finish="tool_calls",
        prefill_s=8,
        decode_s=1,
        wall_s=10,
    )
    with pytest.raises(ValueError):
        split({**call, **bad}, 44)
