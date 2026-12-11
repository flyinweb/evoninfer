"""Exercise the existing-build crossover gate without running a model."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_m2_uplift as uplift  # noqa: E402
from measure_m2_agent import CONTROL, summarize  # noqa: E402

STUDY = (
    ROOT / "docs/performance/experiments/m2max-verified-argument-block/attempts"
)


@pytest.fixture
def evidence():
    (path,) = STUDY.glob("*/cases.json")
    report, _ = uplift.reviewed(path)
    return report, json.loads(CONTROL.read_bytes())


def test_actual_result_misses_threshold_and_holdout_latency(evidence):
    report, frozen = evidence
    failures = uplift.evaluate(report, frozen)
    assert any(
        "pooled" in f and "historical target 60.53" in f for f in failures
    )
    assert any("holdout P95" in f for f in failures)


def test_edits_to_summary_or_inputs_are_detected(evidence):
    report, frozen = evidence
    report["cohorts"]["pooled"][report["profile"]]["correct_per_minute"] = 999
    with pytest.raises(ValueError, match="cohort totals"):
        uplift.evaluate(report, frozen)
    report["arms"][0]["trial"]["cases"][0]["input_sha256"] = "wrong"
    with pytest.raises(ValueError, match="fingerprints"):
        uplift.evaluate(report, frozen)


def test_complete_faster_synthetic_cases_pass_numeric_gate(evidence):
    report, frozen = evidence
    report = copy.deepcopy(report)
    for arm in report["arms"]:
        if arm["profile"] == report["profile"]:
            trial = arm["trial"]
            trial["wall_s"] /= 2
            for case in trial["cases"]:
                case["wall_s"] /= 2
    report["cohorts"] = summarize(report["arms"], frozen, report["profile"])
    assert uplift.evaluate(report, frozen) == []
    report["timing_mode"] = "loaded-diagnostic"
    assert uplift.evaluate(report, frozen) == [
        "Loaded diagnostic timings cannot qualify for promotion"
    ]
    del report["timing_mode"]
    report["arms"][0]["warmup_passed"] = False
    assert any("warmup" in f for f in uplift.evaluate(report, frozen))


def test_discarded_pair_requires_measured_contention_and_preserves_failures(
    evidence,
):
    report, frozen = evidence
    discarded = copy.deepcopy(report["arms"][0])
    discarded["outside_cpu"] = {
        "limit_cpu_pct": 300,
        "contended": True,
        "samples": [{"total_cpu_pct": 200}, {"total_cpu_pct": 400}],
    }
    report["discarded_pairs"] = [[discarded]]
    with pytest.raises(ValueError, match="measured external"):
        uplift.evaluate(report, frozen)
    discarded["outside_cpu"]["samples"][0]["total_cpu_pct"] = 400
    discarded["warmup_passed"] = False
    assert any(
        "Discarded" in failure for failure in uplift.evaluate(report, frozen)
    )


def test_stable_visible_replies_cannot_hide_accepted_cache_drift(evidence):
    report, frozen = evidence
    old = report["profile"]
    report["profile"] = "resident-vector"
    for arm in report["arms"]:
        if arm["profile"] == old:
            arm["profile"] = report["profile"]
    oracle = (
        ROOT
        / "docs/performance/experiments/m2max-stable-resident-rollback/attempts/20261210T213800Z-ce3eff86/cases.json"
    )
    native, _ = uplift.reviewed(oracle)
    report["oracle"] = native["oracle"]
    assert all(
        c["matched_control"]
        for a in report["oracle"]["arms"]
        for c in a["cases"]
    )
    report["cohorts"] = summarize(report["arms"], frozen, report["profile"])
    failures = uplift.evaluate(report, frozen)
    assert (
        sum(
            "joint match failed the stable state or score check" in f
            for f in failures
        )
        == 2
    )
    assert not any("miss failed the stable state" in f for f in failures)


def test_quality_belongs_to_the_candidate_and_preserves_code_assertions(
    evidence,
    monkeypatch,
):
    """A fast timing record cannot inherit the grades of an unrelated candidate."""
    timing, frozen = evidence
    (first,) = STUDY.glob("*/cases.json")
    _, receipt = uplift.reviewed(first)
    quality_root = (
        ROOT / "docs/performance/experiments/m2max-argument-workloads/attempts"
    )
    (ledger,) = quality_root.glob("*/cases.json")
    quality, proof = uplift.reviewed(ledger)
    # Replay the reviewed experiment against its frozen source revision.
    monkeypatch.setattr(
        uplift.gate, "source_digest", lambda: frozen["source_sha256"]
    )
    losses = uplift.candidate_quality(timing, receipt, quality, proof, frozen)
    assert any("17/31 code assertions, incumbent 21/31" in f for f in losses)
    with pytest.raises(ValueError, match="differs from the measured engine"):
        uplift.candidate_quality(
            timing,
            receipt,
            dict(quality, source_sha256="0" * 64),
            proof,
            frozen,
        )
    with pytest.raises(ValueError, match="this candidate"):
        uplift.candidate_quality(
            timing, dict(receipt, case_sha256="0" * 64), quality, proof, frozen
        )
    with pytest.raises(ValueError, match="this candidate"):
        uplift.candidate_quality(
            dict(timing, profile="different"), receipt, quality, proof, frozen
        )
