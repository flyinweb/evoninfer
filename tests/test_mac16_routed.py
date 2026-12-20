"""Check balanced AX-03 samples before interpreting a routed-only time share."""

from pathlib import Path

import pytest


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mac16_routed

    return check_mac16_routed


def sample(kind):
    from check_mac16_spans import Span

    result = []
    for index in range(12):
        split = (index % 4 in (1, 2)) != (kind == "code")
        result.append(
            Span(
                index,
                118,
                0,
                117 if split else 118,
                2048,
                117,
                0,
                0,
                0,
                1,
                11,
                1,
            )
        )
        if split:
            result.append(Span(index, 118, 117, 118, 0, 0, 1, 0, 0, 11, 12, 1))
    return result


@pytest.mark.parametrize("kind", ["agent", "code"])
def test_balance_and_missing_batches(checker, kind):
    rows = sample(kind)
    data = checker.batches(rows, kind)
    assert sum(r["split"] for r in data) == 6
    assert sum(r["position"] for r in data if r["split"]) == 39
    with pytest.raises(ValueError, match="Missing full"):
        checker.batches([r for r in rows if r.graph != 11], kind)
    with pytest.raises(ValueError, match="Wrong split"):
        checker.batches(rows, "code" if kind == "agent" else "agent")
    rows[0] = rows[0]._replace(routed=116)
    with pytest.raises(ValueError, match="Missing routed"):
        checker.batches(rows, kind)


def test_recorded_split_does_not_qualify(checker):
    root = Path(__file__).resolve().parents[1] / "docs/performance/experiments"
    attempt = root / "mac16-metal-routed/attempts/20261219T063750Z-2a1f4124"
    report = checker.check(attempt)
    assert not report["prioritize_routed"]
    assert report["tasks"]["agent"]["envelope_delta"] > 0.05
    assert all(task["routed_share"] < 0.50 for task in report["tasks"].values())
