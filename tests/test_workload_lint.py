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
    timing = json.loads((lint.EVIDENCE / "performance-gate.json").read_text())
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
