"""Keep a truncated live conversation in the quality gate and expose regressions."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def measured(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import workload_lint as lint

    report = json.loads(
        (lint.EVIDENCE / "agent-throughput-first-workloads.json").read_text()
    )
    timing = {
        key: report[key]
        for key in (
            "source_sha256",
            "native_sha256",
            "fusion_sha256",
            "profile",
            "bundle_files",
            "hardware",
        )
    }
    timing["protocol"] = {"version": 1}
    # Regrade the archived collection here to test the terminal-error contract.
    monkeypatch.setattr(
        lint.gate, "source_digest", lambda: report["source_sha256"]
    )
    monkeypatch.setattr(
        lint, "evaluator_digest", lambda: report["evaluator_sha256"]
    )
    return lint, report, timing


def test_grade_real_abort_and_each_independent_quality_loss(measured):
    lint, report, timing = measured
    rate, failures = lint.inspect_workloads(report, timing)
    assert rate == pytest.approx(83.14108014906866)
    assert any(
        "13 subsequent tickets unattempted" in reason for reason in failures
    )
    assert any("BFCL/multi_turn_base_105" in reason for reason in failures)
    assert any("long-iteration/ledger-120801" in reason for reason in failures)
    assert any("aider-python/transpose" in reason for reason in failures)


@pytest.mark.parametrize(
    "field", ["truncated", "token_total", "simulator_input", "source"]
)
def test_cannot_substitute_an_unmeasured_pass(measured, field):
    lint, report, timing = measured
    if field == "truncated":
        report["recurrent"]["trials"][0]["cases"].pop()
    if field == "token_total":
        report["recurrent"]["trials"][0]["output_tokens"] += 1
    if field == "simulator_input":
        report["bfcl"]["cases"][0]["input_sha256"] = "0" * 64
    if field == "source":
        timing["source_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        lint.inspect_workloads(report, timing)


def test_new_quality_evidence_requires_all_three_measured_warmups(measured):
    lint, report, timing = measured
    timing["protocol"]["version"] = 2
    with pytest.raises(ValueError, match="quality warmup"):
        lint.inspect_workloads(report, timing)
    report["warmups"] = dict(suites=True, recurrent=False, bfcl=True)
    _, failures = lint.inspect_workloads(report, timing)
    assert "recurrent warmup failed" in failures
    assert "suites warmup failed" not in failures


def test_completed_study_keeps_failed_grade_and_normal_gate_blocks(
    measured, monkeypatch, tmp_path
):
    lint, report, timing = measured
    path = tmp_path / "grades.json"
    clock = tmp_path / "timing.json"
    clock.write_text(json.dumps(timing))
    monkeypatch.setattr(lint, "measure", lambda args, timing: report)
    options = ["--evidence", str(path), "--timing", str(clock)]
    assert (
        lint.main(
            [
                *options,
                "--measure",
                "--record-study",
                "--bundle",
                ".",
                "--bfcl-checkout",
                ".",
            ]
        )
        == 0
    )
    assert json.loads(path.read_text())["acceptance"]["qualified"] is False
    assert lint.main(options) == 1
