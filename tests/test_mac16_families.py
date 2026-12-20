"""Require disjoint time accounting and matched controls for AX-03."""

from pathlib import Path

import pytest


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mac16_families

    return check_mac16_families


def test_nested_intervals_are_never_double_counted(checker):
    from check_mac16_spans import Span

    dense = Span(1, 8, 0, 1, 0, 0, 1, 0, 0, 10, 30, 1)
    nested = dense._replace(first=1, end=2, start_ns=11, end_ns=14)
    crossing = dense._replace(first=2, end=3, start_ns=13, end_ns=17)
    mixed = dense._replace(first=3, end=5, start_ns=33, end_ns=36, attention=1)
    inactive = dense._replace(
        first=5, end=6, dense=0, routed=1, start_ns=36, end_ns=37
    )
    times = checker.partition([crossing, nested, dense, inactive, mixed])
    assert times["overlap"] == 6e-9
    assert times["mixed"] == 4e-9
    assert times["gaps"] == 3e-9
    assert times["dense"] == 14e-9
    assert times["routed"] == 0


def test_opposite_perturbations_cannot_cancel(checker):
    def sample(split):
        return dict(
            split=split,
            envelope_s=1,
            times_s=dict(
                routed=0.2, dense=0.6, recurrent=0.1, attention=0.1, overlap=0
            ),
        )

    first = [sample(i % 2 == 0) for i in range(12)]
    second = [sample(not r["split"]) for r in first]
    assert checker.paired(first, second)["eligible"] == "dense"
    first[0]["times_s"]["overlap"] = 1e-9
    assert checker.paired(first, second)["eligible"] is None
    first[0]["times_s"]["overlap"] = 0
    first[0]["envelope_s"] += 0.4
    second[1]["envelope_s"] -= 0.4
    report = checker.paired(first, second)
    assert report["deltas"]["pooled"] == pytest.approx(0)
    assert report["eligible"] is None
    with pytest.raises(ValueError, match="Unmatched"):
        checker.paired(first, first)


def test_sealed_study_rejects_family_attribution(checker):
    root = Path(__file__).resolve().parents[1] / "docs/performance/experiments"
    attempt = root / "mac16-metal-families/attempts/20261219T100435Z-e7fdbedb"
    report = checker.check(attempt)
    assert report["prioritize"] is None
    for task in report["tasks"].values():
        assert task["overlap_s"] > 0
        assert sum(task["shares"].values()) == pytest.approx(1)
        assert max(task["shares"].values()) < 0.4
        assert abs(task["deltas"]["pooled"]) < 0.05
    assert report["tasks"]["agent"]["deltas"]["ordinary_first"] > 0.05
