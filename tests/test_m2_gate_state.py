"""Catch stale reference results and accidental fallback to an unmeasured gate."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_m2_gate_state as gate  # noqa: E402


@pytest.fixture
def reports():
    report, receipt = gate.reviewed(gate.CANDIDATE)
    ref, _ = gate.reviewed(gate.REFERENCE)
    return report, ref, receipt


def test_committed_states_match(reports):
    gate.check(*reports)


@pytest.mark.parametrize(
    "field", ["scores_sha256", "prefill_scores_sha256", "tokens", "state"]
)
def test_independent_state_or_score_changes_fail(reports, field):
    report, ref, receipt = reports
    phase = report["arms"][3]["phases"]["8/generated-1"]
    if field == "state":
        phase["state"]["draft_physical_sha256"] = "bad-draft"
    elif field == "tokens":
        phase["tokens"] = [-1]
    else:
        phase[field] = "bad-score"
    with pytest.raises(ValueError, match="Independent"):
        gate.check(report, ref, receipt)


def test_two_workers_cannot_agree_on_a_wrong_result(reports):
    report, ref, receipt = reports
    for arm in report["arms"][2:4]:
        arm["phases"]["8/generated-0"]["prefill_argmax"] = -1
    with pytest.raises(ValueError, match="four-row"):
        gate.check(report, ref, receipt)


def test_no_fallback_or_missing_shape(reports):
    report, ref, receipt = reports
    invalid = copy.deepcopy(report)
    invalid["arms"][2]["phases"]["6/generated-0"]["specialized_calls"] = 0
    with pytest.raises(ValueError, match="dispatch"):
        gate.check(invalid, ref, receipt)
    del report["arms"][2]["phases"]["6/generated-0"]
    with pytest.raises(ValueError, match="ladder"):
        gate.check(report, ref, receipt)
