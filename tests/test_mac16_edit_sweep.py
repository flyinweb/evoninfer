"""Offline checks for the edit-position crossover and exact operation grading."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def sweep(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_edit_sweep

    return measure_mac16_edit_sweep


@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("kind", ["agent", "code"])
def test_first_changed_record_and_evidence(sweep, block, kind):
    fixtures = [sweep.fixture(kind, block, p) for p in sweep.PHASES]
    assert fixtures[0] == fixtures[1]
    assert all(
        t == fixtures[0][1] and m[0] == fixtures[0][0][0] for m, t in fixtures
    )
    bodies = [m[1]["content"] for m, t in fixtures]
    for a, b, (lo, hi) in zip(
        bodies[1:-1],
        bodies[2:],
        ((0.1, 0.21), (0.45, 0.62), (0.8, 0.96)),
        strict=True,
    ):
        change = next(
            i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y
        )
        assert lo < change / len(a) < hi
    original = [
        dict(role="tool", content='{"receipt":"abc","status":"passed"}')
    ]
    for i, phase in enumerate(sweep.PHASES):
        result = sweep.payload(kind, original, [], phase)
        obj = json.loads(result["messages"][0]["content"])
        assert len(obj.pop("validation_log", "").splitlines()) == (
            36 if i % 2 else 0
        )
        assert obj == json.loads(original[0]["content"])
        with pytest.raises(ValueError):
            sweep.grader(kind, block, phase)(
                kind, "read_ci_run", dict(ticket="CI-94217")
            )
