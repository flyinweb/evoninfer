"""Keep the mirrored Metal diagnostic independent from release approval."""

from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mma_locality

    return check_mma_locality


def inputs(probe):
    return [
        f"{i} {pos} {arm} {copies} {2051 * copies} {10 + pos * arm} true true true 0"
        for i, pos, arm, copies in probe.schedule()
    ]


def test_reverse_uses_logical_position(probe):
    lines = inputs(probe)
    assert len(lines) == 50
    forward, reverse = probe.grade(lines)
    assert forward == reverse
    assert forward["fixed_ms"]["ratio"] == 1
    assert forward["paired_ratio"]["ratio"] == pytest.approx(19.5 / 11.5)
    for changed in (lines[1:], lines + lines[-1:], lines[::-1]):
        with pytest.raises(ValueError):
            probe.grade(changed)


@pytest.mark.parametrize(
    "index,value",
    [
        (0, "2"),
        (1, "3"),
        (2, "1"),
        (3, "3"),
        (4, "1"),
        (5, "nan"),
        (5, "0"),
        (5, "inf"),
        (6, "false"),
        (7, "false"),
        (8, "false"),
        (9, "2"),
    ],
)
def test_invalid_warmup_rejects_entire_probe(probe, index, value):
    lines = inputs(probe)
    fields = lines[0].split()
    fields[index] = value
    lines[0] = " ".join(fields)
    with pytest.raises(ValueError):
        probe.grade(lines)


def test_saved_probe_replays_without_metal(probe):
    study = probe.ROOT / "docs/performance/experiments/mac16-mma-locality"
    result = probe.audit(study / "attempts/20261219T220747Z-f1d516ce")
    assert result == probe.load(study / "audit.json")
    assert result["admitted"]
    assert not result["footprint_signal"]
    assert not result["product_qualified"]
