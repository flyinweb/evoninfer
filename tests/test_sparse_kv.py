"""Sparse attention must match every output before timing is evaluated."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/performance/experiments"


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_sparse_kv as check

    study = STUDIES / "mac16-contract-kv"
    (attempt,) = (study / "attempts").iterdir()
    return (
        check,
        attempt,
        check.load(attempt / "cases.json"),
        check.load(attempt / "receipt.json"),
    )


def test_replay(screen):
    check, attempt, _, _ = screen
    assert check.audit(attempt) == check.load(
        attempt.parent.parent / "audit.json"
    )
    assert check.audit(attempt)["eligible_for_model_trial"] == [4]


@pytest.mark.parametrize("name", ["share", "rounded", "register"])
def test_prior_arms(screen, name):
    check = screen[0]
    for file in (STUDIES / f"mac16-{name}-kv").glob("attempts/*/cases.json"):
        case = json.loads(file.read_text())
        if case.get("returncode") == 0:
            assert (
                check.grade(case["lines"], registers=name != "share")
                == case["report"]
            )
            assert not case["report"]["eligible"]
        else:
            with pytest.raises(ValueError):
                check.grade(case["lines"], registers=name != "share")


@pytest.mark.parametrize(
    "field,bad",
    [
        (1, "4"),
        (2, "8"),
        (3, "nan"),
        (4, "false"),
        (5, "false"),
        (6, "false"),
        (7, "1024"),
    ],
)
def test_bad_intervals(screen, field, bad):
    check, _, data, receipt = screen
    parts = data["lines"][2].split()
    parts[field] = bad
    data["lines"][2] = " ".join(parts)
    with pytest.raises(ValueError):
        check.regrade(data, receipt)


def test_reject_contention_and_slow_controls(screen):
    check, _, data, receipt = screen
    receipt["command_cpu"]["host_busy_fraction"] = 0.61
    assert not check.regrade(data, receipt)["eligible_for_model_trial"]
    receipt["command_cpu"]["host_busy_fraction"] = 0.20
    fields = data["lines"][3].split()
    fields[3] = "300.0"
    data["lines"][3] = " ".join(fields)
    data["report"] = check.grade(data["lines"], registers=True)
    assert data["report"]["eligible"]
    assert not check.regrade(data, receipt)["eligible_for_model_trial"]
