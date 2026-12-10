"""Keep an identical top token from masking changing scores or cache state."""

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_m2_short_state as gate  # noqa: E402


@pytest.fixture
def observed():
    (record,) = (
        ROOT / "docs/performance/experiments/m2max-split-gate16/attempts"
    ).glob("*/cases.json")
    cases, receipt = gate.reviewed(record)
    oracle, _ = gate.reviewed(gate.ORACLE)
    return cases, receipt, oracle


def test_a_stable_greedy_token_cannot_hide_cache_and_score_drift(observed):
    failures = gate.check(*observed)
    assert [int(text.split()[0]) for text in failures] == [9, 12, 15, 16]
    assert "8 vocabulary digests" in failures[1]
    assert "state differs" in failures[1]


def test_equal_repeats_pass_until_a_following_draft_changes(observed):
    cases, receipt, oracle = observed
    left, right = cases["workers"][1:3]
    for ref, repeat in zip(
        left["cases"], reversed(right["cases"]), strict=True
    ):
        for trial in ref["trials"][1:]:
            trial.update(
                scores_sha256=ref["trials"][0]["scores_sha256"],
                selected=ref["trials"][0]["selected"],
            )
        repeat.update(copy.deepcopy(ref))
    assert gate.check(cases, receipt, oracle) == []
    left["cases"][2]["continuation_state"]["draft_physical_sha256"] = "e" * 64
    assert gate.check(cases, receipt, oracle)[0].startswith("12 rows")


def test_missing_worker_path_or_reordered_shapes_are_rejected(observed):
    cases, receipt, oracle = observed
    worker = cases["workers"][1]
    worker["cases"][1]["trials"][1]["split_gate16_calls"] = 0
    with pytest.raises(ValueError, match="target path"):
        gate.check(cases, receipt, oracle)
    worker["cases"].reverse()
    with pytest.raises(ValueError, match="ladder"):
        gate.check(cases, receipt, oracle)
