"""Prevent partial actions or altered diagnostic conditions passing as a restore."""

from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_32k_restore as gate

    attempt = (
        gate.ROOT
        / "docs/performance/experiments/qwen-32k-restore/attempts/20261217T163933Z-0eed3698"
    )
    return gate, gate.load(attempt / "cases.json")


def test_separates_first_action_from_recall(replay):
    gate, data = replay
    assert gate.check(data) == ["quote", "format", "labeled-format"]
    gate.main()


@pytest.mark.parametrize(
    "field,value",
    [
        ("cached", 0),
        ("input_sha256", "other"),
        ("done", False),
        ("finish", "stop"),
        ("arguments", {}),
    ],
)
def test_every_replayed_action_counts(replay, field, value):
    gate, data = replay
    data["cases"][1]["calls"][0][field] = value
    with pytest.raises(ValueError):
        gate.check(data)
