"""Guard short admission spans against missing or wrapped CPU counters."""

import sys
from pathlib import Path

import pytest


def test_core_totals(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import perf_cores as meter

    assert meter.totals([10, 20, 30, 40, 1, 2, 3, 4], 2) == (11, 22, 33, 44)
    with pytest.raises(ValueError):
        meter.totals([1, 2, 3, 4], 2)
    with pytest.raises(ValueError):
        meter.totals([], 0)
    start = meter.Reading(
        1, meter.totals([2**32 - 2, 0, 1, 0, 1, 0, 0, 0], 2), 0
    )
    end = meter.Reading(2, meter.totals([1, 0, 8, 0, 1, 0, 0, 0], 2), 0)
    assert meter.interval(start, end)["host_busy_fraction"] == pytest.approx(
        0.3
    )
    assert meter.interval(start, meter.Reading(2, start.ticks, 0)) is None
    assert meter.interval(None, end) is None
    if sys.platform == "darwin":
        assert len(meter.sample().ticks) == 4
