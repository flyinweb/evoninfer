"""Recompute recurrent performance explanations from the API ledger."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_recurrent_profiles import compare  # noqa: E402
from desktop_download import digest  # noqa: E402

STUDY = ROOT / "docs/performance/experiments/m2max-vector-recurrent-source"
LEDGER = STUDY / "attempts/20261210T214904Z-1492c9e0/cases.json"


def test_each_ticket_and_first_divergence_match_the_review():
    report = json.loads(LEDGER.read_bytes())
    result = compare(report, "original", "vector")
    assert json.loads((STUDY / "paired-turns.json").read_bytes()) == {
        "source_sha256": digest(LEDGER),
        "seeds": result,
    }
    assert all(
        s["first_different_reply"]["same_input_history"]
        for s in result.values()
    )
    assert (
        sum(s["totals"]["original"]["other_tokens"] for s in result.values())
        == 1726
    )
    assert (
        sum(s["totals"]["vector"]["other_tokens"] for s in result.values())
        == 1726
    )


def test_changed_runbook_and_unmetered_reasoning_are_detected():
    report = json.loads(LEDGER.read_bytes())
    trial = report["arms"][0]["trial"]
    original = trial["runbook_sha256"]
    trial["runbook_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Different recurrent workload"):
        compare(report, "original", "vector")
    trial["runbook_sha256"] = original
    trial["cases"][0]["turns"][0]["reasoning_tokens"] = None
    with pytest.raises(ValueError, match="reasoning token counts"):
        compare(report, "original", "vector")
