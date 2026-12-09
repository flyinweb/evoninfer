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
    timing = json.loads(
        (lint.EVIDENCE / "agent-throughput-first-timing.json").read_text()
    )
    installed = json.loads(
        (lint.EVIDENCE / "recurrent-profile-investigation.json").read_text()
    )["profiles"]["installed-control"]
    report["recurrent_control"] = dict(
        trials=installed["trials"],
        manifest_sha256=lint.CONTROL_MANIFEST_SHA256,
        native_sha256=json.loads(lint.gate.PEERS.read_text())["arms"]["evon"][
            "native_sha256"
        ],
    )
    # Regrade the archived collection here to test the terminal-error contract.
    monkeypatch.setattr(
        lint, "RECURRENT_GROUPS", {"regression": (27131, 84137)}
    )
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


def test_fast_regression_cannot_mask_a_slow_confirmation(measured, monkeypatch):
    lint, report, timing = measured
    pilot = json.loads(
        (lint.EVIDENCE / "agent-verified-history-pilot.json").read_text()
    )
    report["recurrent"] = pilot
    regression, confirmation = pilot["trials"]
    monkeypatch.setattr(
        lint,
        "RECURRENT_GROUPS",
        {
            "regression": (regression["seed"],),
            "confirmation": (confirmation["seed"],),
        },
    )
    regression["elapsed_s"] = regression["output_tokens"] / 200
    confirmation["elapsed_s"] = confirmation["output_tokens"] / 95
    rate, failures = lint.inspect_workloads(report, timing)
    assert rate > 100
    assert any("confirmation end-to-end 95.00" in f for f in failures)


@pytest.mark.parametrize(
    "field",
    [
        "truncated",
        "token_total",
        "simulator_input",
        "source",
        "runbook",
        "hint_width",
        "missing_confirmation",
    ],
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
    if field == "runbook":
        report["recurrent"]["trials"][0]["runbook_sha256"] = "0" * 64
    if field == "hint_width":
        report["recurrent"]["trials"][0]["user_hint_width"] = 16
    if field == "missing_confirmation":
        lint.RECURRENT_GROUPS["confirmation"] = (39017, 67283)
    with pytest.raises(ValueError):
        lint.inspect_workloads(report, timing)


def test_token_inflation_cannot_pass_a_slower_job_rate(measured):
    lint, report, timing = measured
    report["recurrent"] = json.loads(
        (lint.EVIDENCE / "agent-verified-history-pilot.json").read_text()
    )
    rate, failures = lint.inspect_workloads(report, timing)
    assert rate > 100
    assert any(
        "30.43 correct jobs/min, installed floor 32.73" in f for f in failures
    )
