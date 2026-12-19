"""AX-03. Keep observations and qualification decisions separate."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import steady_mma_report

    return steady_mma_report


def traces(report):
    return {
        name: dict(
            batches=[191] + [2048] * 10 + [2044],
            batch_gpu_s=[100, 1, 3, 2, 4, 100, 100, 7, 5, 6, 8, 100],
            request_io=dict(read_bytes=0, pageins=0),
            gpu_share=0.97,
            exposed_ready_s=0.01,
        )
        for name in report.TASKS
    }


def test_equal_width_disjoint_windows(report):
    original = traces(report)
    tasks = report.summarize(deepcopy(original))
    for metrics in tasks.values():
        assert metrics["first_four_median_s"] == 2.5
        assert metrics["last_four_median_s"] == 6.5
        assert metrics["late_over_early"] == 2.6
        assert metrics["full_batches"] == 10
    original.pop("cold_code")
    with pytest.raises(ValueError, match="Four prompt"):
        report.summarize(original)


@pytest.mark.parametrize("issue", ["overlap", "missing", "nan", "negative"])
def test_invalid_windows(report, issue):
    rows = traces(report)
    row = rows["warm_code"]
    if issue == "overlap":
        row["batches"][1:4] = [2044] * 3
    elif issue == "missing":
        row["batch_gpu_s"].pop()
    else:
        row["batch_gpu_s"][1] = float("nan") if issue == "nan" else -1
    with pytest.raises(ValueError):
        report.summarize(rows)


def test_reviewed_timeline_replays_without_model_or_gpu(report):
    study = report.CONTROL.parents[2] / "mac16-steady-timeline"
    data = report.decide(study / "attempts/20261219T210628Z-7d9345c3")
    assert data == report.load(study / "audit.json")
    assert data["accepted_diagnostic"] and not data["product_qualified"]
    assert data["prioritize_device_profiling"]
    assert data["detail"]["warm_pass"] and not data["detail"]["cold_pass"]
    assert all(s["late_over_early"] > 1 for s in data["histories"].values())
