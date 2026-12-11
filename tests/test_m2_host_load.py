"""Cover process ownership and contention checks on a shared benchmark host."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import measure_m2_agent as trial  # noqa: E402
from experiments import host_load  # noqa: E402
from experiments.host_load import CpuContention, contention, outside_cpu  # noqa: E402


def test_external_cpu_includes_siblings_and_excludes_nested_model_workers():
    rows = [
        (1, 0, 1),
        (10, 1, 2),
        (20, 10, 3),
        (21, 10, 400),
        (22, 20, 100),
        (23, 22, 600),
        (25, 1, 50),
    ]
    assert outside_cpu(rows, 20) == {"total_cpu_pct": 450, "max_cpu_pct": 400}


def test_transients_and_sustained_external_activity():
    def observations(*values):
        return [{"total_cpu_pct": value} for value in values]

    assert not contention(observations(400, 99, 300), 300)
    assert contention(observations(99, 300, 400), 300)


def test_loaded_diagnostic_keeps_the_trial_and_flags_busy_samples(monkeypatch):
    monkeypatch.setattr(host_load.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(
        host_load, "sample", lambda: {"total_cpu_pct": 900, "max_cpu_pct": 850}
    )
    record = {}
    with host_load.monitor(record, enforce=False):
        record["completed"] = True
    assert record["completed"] and record["contended"]
    assert len(record["samples"]) >= 2


def test_only_contention_retries_both_arms_and_retains_their_results(
    monkeypatch,
):
    monkeypatch.setattr(trial.gate, "SEEDS", [11, 22])
    monkeypatch.setattr(trial, "wait_idle", lambda: None)
    runs = []
    report = {"arms": [], "discarded_pairs": []}

    def run(arm):
        runs.append((arm["seed"], arm["profile"]))
        arm["warmup_passed"] = False
        if len(runs) == 2:
            raise CpuContention

    trial.measure_pairs(report, "fast", run, lambda: None, True)
    assert runs == [(11, "control"), (11, "fast")] * 2 + [
        (22, "fast"),
        (22, "control"),
    ]
    assert len(report["arms"]) == 4
    assert [a["warmup_passed"] for a in report["discarded_pairs"][0]] == [
        False,
        False,
    ]

    def failed(_):
        raise RuntimeError("sampling failed")

    with pytest.raises(RuntimeError, match="sampling failed"):
        trial.measure_pairs(
            {"arms": [], "discarded_pairs": []},
            "fast",
            failed,
            lambda: None,
            True,
        )
