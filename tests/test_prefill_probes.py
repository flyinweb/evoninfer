"""Replay every GPU interval without requiring Metal or local weight files."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["panel", "direct"])
def probe(monkeypatch, request):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import prefill_panel

    d = ROOT / "docs/performance/experiments" / f"mac16-{request.param}"
    (data,) = [
        json.loads(p.read_text())
        for p in d.glob("attempts/*/cases.json")
        if json.loads((p.parent / "receipt.json").read_text())["status"]
        == "complete"
    ]
    return data, lambda lines: prefill_panel.grade(
        lines, direct=request.param == "direct"
    )


def test_replay_and_reject_missing_intervals(probe):
    data, grade = probe
    lines = data["lines"]
    assert len(lines) == 294 and grade(lines) == data["summary"]
    for broken in (lines[1:], lines[:-1], lines + lines[-1:]):
        with pytest.raises(ValueError):
            grade(broken)


@pytest.mark.parametrize(
    "index,value", [(5, "3"), (6, "nan"), (7, "false"), (8, "false"), (9, "1")]
)
def test_reject_wrong_arm_time_parity_guard_and_workspace(probe, index, value):
    data, grade = probe
    lines = data["lines"][:]
    fields = lines[4].split()
    fields[index] = value
    lines[4] = " ".join(fields)
    with pytest.raises(ValueError):
        grade(lines)


@pytest.mark.parametrize("rows", [1024, 1032, 2048, 4096, 32768])
def test_gqa_grid_permutation(rows):
    """Every output has exactly one writer, including non-power-of-two tails."""
    for token in range(rows):
        for head in range(16):
            x = (token % (rows >> 3)) * 8 + (head & 7)
            y = (head & 8) + token // (rows >> 3)
            assert 0 <= x < rows and 0 <= y < 16
            assert (y & 8) + (x & 7) == head
            assert (x >> 3) + (y & 7) * (rows >> 3) == token


def test_loaded_image_and_sparse_shape_required(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_mac16_gqa as check

    study = ROOT / "docs/performance/experiments/mac16-gqa"
    (attempt,) = (study / "attempts").iterdir()
    assert check.audit(attempt) == check.load(study / "audit.json")
    original = check.load
    for change in (
        dict(sparse_dispatch=[2048, 0, 4]),
        dict(metal_sha256="0" * 64),
        dict(width=512),
    ):

        def tamper(path, update=change):
            data = original(path)
            if path.name == "cases.json":
                data.update(update)
            return data

        monkeypatch.setattr(check, "load", tamper)
        with pytest.raises(ValueError):
            check.audit(attempt)
