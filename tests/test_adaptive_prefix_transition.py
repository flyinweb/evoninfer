"""Reject missing, stale and cross-mask disk restore evidence."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import adaptive_prefix_transition

    return adaptive_prefix_transition


@pytest.fixture
def attempt(driver):
    return (
        driver.ROOT
        / "docs/performance/experiments/mac16-adaptive-prefix/attempts/20261220T064032Z-e0b89e9f"
    )


def test_transition_evidence_is_bound_to_source(driver, attempt):
    result = driver.audit(attempt)
    assert result == driver.load(attempt.parents[1] / "audit.json")
    assert result["simulated_pressure"] and not result["product_qualified"]
    assert result["disk_restores"] == 2 and result["fresh_writes"] == 3


@pytest.mark.parametrize(
    "fault",
    [
        "reuse_on_fallback",
        "stale_answer",
        "no_restore",
        "wrong_launch",
        "owner",
        "worker",
        "truncation",
        "mask",
        "storage_error",
        "missing_row",
    ],
)
def test_reject_wrong_route_or_stale_checkpoint(driver, attempt, fault):
    data = driver.load(attempt / "cases.json")
    rows = data["rows"]
    if fault == "reuse_on_fallback":
        rows[1]["prefix"]["reads"] += 1
    elif fault == "stale_answer":
        rows[3]["wire"] = rows[2]["wire"]
    elif fault == "no_restore":
        rows[2]["prefix"]["reads"] = 0
    elif fault == "wrong_launch":
        data["launches"][1]["mask"] = data["launches"][0]["mask"]
    elif fault == "owner":
        reply = json.loads(rows[4]["wire"])
        reply["usage"]["prompt_tokens_details"]["cached_tokens"] = 2048
        rows[4]["wire"] = json.dumps(reply)
    elif fault == "worker":
        rows[1]["after"]["starts"] = 1
    elif fault == "truncation":
        reply = json.loads(rows[3]["wire"])
        reply["choices"][0]["finish_reason"] = "length"
        rows[3]["wire"] = json.dumps(reply)
    elif fault == "mask":
        rows[3]["mask"] = [2048]
    elif fault == "storage_error":
        rows[0]["prefix"]["failures"] = 1
    elif fault == "missing_row":
        rows.pop()
    with pytest.raises(ValueError):
        driver.grade(data)


def test_transition_is_a_fault_check_not_a_physical_16gb_pass(driver, attempt):
    import metal_coverage

    ((cell, entry),) = [
        (cell, record)
        for cell in metal_coverage.coverage()["catalog"]
        for record in cell["fault_checks"]
        if record["attempt"] == attempt.name
    ]
    assert (cell["chip"], cell["ram_gib"]) == ("M2 Max", 96)
    assert entry["simulated_ram"] and entry["simulated_pressure"]
    assert entry["disk_restores"] == 2 and not entry["product_qualified"]
