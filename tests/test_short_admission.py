"""Admission, short tools and the timing gate must fail independently."""

from copy import deepcopy
from pathlib import Path

import pytest

STUDIES = Path(__file__).resolve().parents[1] / "docs/performance/experiments"


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(STUDIES.parents[2] / "scripts"))
    import check_short_admission

    return check_short_admission


def test_no_retry_after_busy_sample(checks, monkeypatch):
    import measure_short_admission as driver

    rows = []
    monkeypatch.setattr(driver.time, "sleep", lambda _: None)
    monkeypatch.setattr(driver.perf_host, "sample", lambda: None)
    samples = iter([0.2, 0.601, 0.1])
    monkeypatch.setattr(
        driver,
        "span",
        lambda _: dict(host_busy_fraction=next(samples), pressure=1, wall_s=2),
    )
    with pytest.raises(ValueError, match="headroom"):
        driver.admit(rows)
    assert len(rows) == 2 and next(samples) == 0.1


@pytest.mark.parametrize(
    "failure",
    ["missing", "short", "overload", "pressure", "primer", "code", "partial"],
)
def test_reject_single_bad_interval(checks, failure):
    def reading():
        return dict(host_busy_fraction=0.60, wall_s=2, pressure=1)

    def request():
        return dict(
            wall_s=2, host=reading(), before=[reading() for _ in range(3)]
        )

    data = dict(
        admission=[reading() for _ in range(3)],
        primer=request(),
        cold=[dict(calls=[request() for _ in range(3)]) for _ in range(2)],
    )
    assert checks.verify_load(data) == 0.60
    if failure == "missing":
        data["admission"].pop()
    elif failure == "short":
        data["cold"][0]["calls"][0]["before"][2]["wall_s"] = 1
    elif failure == "overload":
        data["cold"][0]["calls"][1]["host"]["host_busy_fraction"] = 0.6001
    elif failure == "pressure":
        data["cold"][0]["calls"][2]["host"]["pressure"] = 2
    elif failure == "primer":
        data["primer"]["host"] = None
    elif failure == "code":
        data["cold"][1]["calls"][2]["host"]["wall_s"] = 1.9
    else:
        data["cold"][1]["calls"].pop()
    with pytest.raises(ValueError):
        checks.verify_load(data)


@pytest.mark.parametrize(
    "field", ["prompt", "cached", "output", "text", "finish", "arguments"]
)
def test_compare_short_task(checks, field):
    (path,) = (STUDIES / "mac16-short-action/attempts").iterdir()
    prior = checks.load(path / "cases.json")
    data = deepcopy(prior)
    row = data["cold"][0]["calls"][-1]
    row["parts"][0]["id"] = "different"
    checks.match(data, prior)
    if field == "arguments":
        row["parts"][0]["function"][field] = "{}"
    else:
        row[field] = None
    with pytest.raises(ValueError):
        checks.match(data, prior)


def test_exact_replay(checks):
    study = STUDIES / "mac16-short-admission"
    (path,) = (study / "attempts").iterdir()
    assert checks.audit(path) == checks.load(study / "audit.json")
