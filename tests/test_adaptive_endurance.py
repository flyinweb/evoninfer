"""AX-05/08/09/15. Enforce identity, pressure and immutable inputs across a soak."""

from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import adaptive_endurance

    return adaptive_endurance


def test_rotation_covers_every_fault_without_reusing_a_request(study):
    steps = list(study.schedule())
    assert len(steps) == len({study.fingerprint(s[2]) for s in steps}) == 259
    assert [i for i, step in enumerate(steps) if step[1] is None] == [
        0,
        129,
        258,
    ]
    for epoch in range(8):
        rows = [s[1] for s in steps if s[0] == epoch and s[1] is not None]
        assert Counter(rows) == Counter(study.recovery.fixtures())
        for fault, valid in zip(rows[::2], rows[1::2], strict=True):
            assert fault[:3] == valid[:3]
            assert fault[-1] in ("limit", "schema")
            assert valid[-1] == "recover"


@pytest.mark.parametrize(
    "fault",
    [
        dict(same_worker=False),
        dict(same_runtime=False),
        dict(starts=2),
        dict(pressure=0),
        dict(pressure=2),
        dict(pressure=4),
        dict(accounted=0),
        dict(peak=13 << 30),
        dict(peak=10 << 30),
        dict(limit=13 << 30),
        dict(blocked=True),
    ],
)
def test_every_response_requires_the_same_live_reader_and_budget(study, fault):
    healthy = dict(
        same_worker=True,
        same_runtime=True,
        starts=1,
        pressure=1,
        accounted=11 << 30,
        peak=12 << 30,
        limit=12 << 30,
        blocked=False,
    )
    study.healthy(healthy)
    with pytest.raises(ValueError, match="resource limit"):
        study.healthy(healthy | fault)


@pytest.fixture
def attempt(study):
    return (
        study.ROOT
        / "docs/performance/experiments/mac16-adaptive-endurance/attempts/20261220T053729Z-27c57f96"
    )


def test_bound_screen_is_separate_from_signed_qualification(study, attempt):
    import metal_coverage

    result = study.audit(attempt)
    assert result == study.load(attempt.parents[1] / "audit.json")
    assert not result["product_qualified"]
    cells = metal_coverage.coverage()["catalog"]
    matching = [
        cell
        for cell in cells
        if any(r["attempt"] == attempt.name for r in cell["endurance"])
    ]
    assert [(cell["chip"], cell["ram_gib"]) for cell in matching] == [
        ("M2 Max", 96)
    ]


@pytest.mark.parametrize(
    "fault", ["hit", "identity", "missing", "host", "input", "order"]
)
def test_an_intermediate_failure_cannot_be_averaged_out(study, attempt, fault):
    data = study.load(attempt / "cases.json")
    rows = data["rows"]
    if fault == "hit":
        rows[129]["cached"] = 1
    elif fault == "identity":
        rows[217]["health"]["same_worker"] = False
    elif fault == "missing":
        rows.pop()
    elif fault == "host":
        data["headroom"][5][1]["host_busy_fraction"] = 0.61
    elif fault == "input":
        rows[42]["input_sha256"] = rows[10]["input_sha256"]
    else:
        rows[70], rows[71] = rows[71], rows[70]
    with pytest.raises(ValueError):
        study.grade(data)


def test_late_memory_growth_and_stale_receipts_fail_independently(
    study, attempt
):
    data = study.load(attempt / "cases.json")
    rows = data["rows"]
    end = rows[-1]["health"]
    end["accounted"] = rows[0]["health"]["accounted"] + (256 << 20) + 1
    end["peak"] = max(end["peak"], end["accounted"])
    result = study.grade(data)
    assert not result["screen_pass"] and not result["failures"]
    data = study.load(attempt / "cases.json")
    same = [
        r
        for r in data["rows"]
        if r["case"] == ["/v1/chat/completions", False, "agent", "recover"]
    ]
    same[-1]["wire"] = same[0]["wire"]
    result = study.grade(data)
    assert not result["screen_pass"] and result["failures"]
