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


def test_crossover_gate_and_receipt_replay(sweep):
    import check_mac16_edit_sweep as check

    attempt = sweep.STUDY / "attempts/20261219T091637Z-94d10a64"
    report = check.audit(attempt)
    assert report["retain"] is False
    for key, pair in report["pairs"].items():
        assert (
            pair["matched"]
            and pair["continuous_faster"]
            and not pair["complete"]
        )
        assert pair["delta_cached"] == [
            0,
            0,
            0,
            0,
            12288 if key.endswith("agent") else 12800,
        ]
        for result in report["results"][key].values():
            assert result["continuous"]["tok_s"] is None
            assert result["including_seed"]["tok_s"] is None
            jobs = result["jobs"]
            assert sum(j["passed"] for j in jobs) == 3
            assert all(
                j["first_correct"]
                and j["disk_ok"]
                and not j["missing"]
                and not j["truncated"]
                for j in jobs
            )
            assert all(j["fenced_receipt"] != j["passed"] for j in jobs)
    row = check.load(attempt / "cases.json")["arms"][0]["cases"][1]
    row["passed"] = True
    del row["error"]
    with pytest.raises(ValueError, match="Misgraded"):
        check.replay(row, 0)
    row["calls"][1]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Request drift"):
        check.replay(row, 0)
