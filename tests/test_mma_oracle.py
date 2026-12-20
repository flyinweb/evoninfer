"""AX-03. Fail closed on missing shapes, nonfinite outputs or overwritten bounds."""

from pathlib import Path

import pytest


@pytest.fixture
def oracle(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mma_oracle

    return check_mma_oracle


def lines(oracle):
    return [
        f"{n} {width} {rows} {n * 4096} 1e-6 1e-6 true true true"
        for n, width, rows in oracle.SHAPES
    ]


def test_full_grid(oracle):
    result = oracle.grade(lines(oracle))
    assert len(result) == 6
    assert sum(t["finite_values"] for t in result) == 37_748_736
    assert sum(t["checked_values"] for t in result) == 319_488
    assert "func probe(" not in oracle.swift()
    assert "func checkRows(" in oracle.swift()


@pytest.mark.parametrize(
    "index,value",
    [
        (0, "1023"),
        (1, "0"),
        (2, "8"),
        (3, "0"),
        (4, "nan"),
        (4, "0.000021"),
        (5, "inf"),
        (5, "0.000051"),
        (6, "false"),
        (7, "false"),
        (8, "false"),
    ],
)
def test_shape_or_error_bound(oracle, index, value):
    raw = lines(oracle)
    fields = raw[0].split()
    fields[index] = value
    raw[0] = " ".join(fields)
    with pytest.raises(ValueError):
        oracle.grade(raw)


def test_missing_duplicate_or_reordered(oracle):
    raw = lines(oracle)
    for candidate in (raw[:-1], raw + raw[:1], raw[::-1]):
        with pytest.raises(ValueError):
            oracle.grade(candidate)


def test_reviewed_oracle_replays_without_compiler_or_weights(oracle):
    study = oracle.ROOT / "docs/performance/experiments/mac16-mma-oracle"
    assert oracle.audit(
        study / "attempts/20261219T211216Z-d3a0f823"
    ) == oracle.load(study / "audit.json")
