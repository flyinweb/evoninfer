"""Require identical recorded task output before considering a Metal repeat."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/performance/experiments"


@pytest.fixture
def comparison(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_mac16_stripe as check

    (file,) = (STUDIES / "mac16-delta-paired").glob("attempts/*/cases.json")
    return check, json.loads(file.read_text())


def test_ignore_transport_ids_and_timings(comparison):
    check, original = comparison
    changed = deepcopy(original)
    first = changed["warm"][0]["calls"][0]
    first["parts"][0]["id"] = "another-request"
    first["wall_s"] += 1
    assert check.outputs(changed) == check.outputs(original)


@pytest.mark.parametrize(
    ("mode", "step", "field"),
    [
        ("cold", 0, "tool"),
        ("cold", 0, "arguments"),
        ("cold", 1, "answer"),
        ("warm", 0, "parts"),
        ("warm", 1, "text"),
        ("warm", 2, "cached"),
        ("warm", 2, "output"),
        ("warm", 2, "finish"),
    ],
)
def test_detect_model_or_cache_drift(comparison, mode, step, field):
    check, original = comparison
    changed = deepcopy(original)
    row = changed[mode][1]["calls"][step]
    if field == "parts":
        row[field][0]["function"]["arguments"] = "{}"
    else:
        row[field] = "changed"
    assert check.outputs(changed) != check.outputs(original)


def test_private_ledger_replays_without_claiming_release(comparison):
    check, _ = comparison
    study = STUDIES / "mac16-stripe"
    (attempt,) = (study / "attempts").iterdir()
    record = check.audit(attempt)
    assert record == check.load(study / "audit.json")
    assert record["matching_outputs"] and record["warm_pass"]
    assert not record["launch_pass"] and not record["cold_pass"]
    assert record["repeat_eligible"] and not record["product_qualified"]
