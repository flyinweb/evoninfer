"""Offline regression tests for the predeclared Metal buffer contrasts."""

from pathlib import Path

import pytest


@pytest.fixture
def ranges(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import attribute_mma_ranges

    return attribute_mma_ranges


def test_replay_all_four_histories(ranges):
    study = ranges.SOURCE.parents[2] / "mac16-range-contrast"
    result = ranges.audit(study / "attempts/20261219T213729Z-3740c4cf")
    assert result == ranges.load(study / "audit.json")
    assert not result["attention_contrast"] and not result["common_slowdown"]
    assert not result["product_qualified"]


def test_matched_triplets_distinguish_shared_and_extra_time(ranges):
    from check_mac16_spans import Span

    rows = []
    for graph in range(12):
        for pos in range(21):
            middle = pos in ranges.CENTERS
            signature = (6, 27, 1, 1) if middle else (6, 24, 0, 2)
            cost = 100 if graph < 8 else (300 if middle else 200)
            rows.append(
                (
                    Span(
                        graph,
                        210,
                        pos * 10,
                        pos * 10 + 10,
                        2048,
                        *signature,
                        10,
                        10 + cost,
                        1,
                    ),
                    1,
                )
            )
    result = ranges.analyze(list(reversed(rows)))
    assert result["flank_ms"]["late_over_early"] == 2
    assert result["paired_ratio"]["late_over_early"] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        ranges.analyze(rows[:-21])
    rows[10] = (rows[10][0]._replace(attention=0), 1)
    with pytest.raises(ValueError):
        ranges.analyze(rows)
