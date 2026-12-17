"""Keep cold, warm and exact-response evidence separate in the Q4 gate."""

from pathlib import Path

import pytest


@pytest.fixture
def matrix(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_32k_replay as gate

    return gate, gate.reviewed()


def test_reviewed_cold_and_warm_matrix(matrix):
    gate, data = matrix
    gate.check(data)


@pytest.mark.parametrize(
    "change",
    [
        "count",
        "warm",
        "cold",
        "receipt",
        "kind",
        "prompt",
        "arm",
        "draft",
        "host",
        "guard",
        "order",
    ],
)
def test_reject_unqualified_replays(matrix, change):
    gate, data = matrix
    arm = data["arms"][2]
    case = arm["cases"][0]
    replay = case["replays"][1]
    if change == "count":
        case["replays"].pop()
    elif change == "warm":
        replay["calls"][0]["cached"] = 23999
    elif change == "cold":
        case["calls"][0]["cached"] = 1
    elif change == "receipt":
        replay["calls"][2]["answer"] = "unverified"
    elif change == "kind":
        case["replays"][1] = arm["cases"][1]["replays"][1]
    elif change == "prompt":
        replay["calls"][0]["prompt"] -= 1
    elif change == "arm":
        data["arms"].pop()
    elif change == "draft":
        arm["startup"]["active"]["dflash"] = False
    elif change == "host":
        data["host"]["ram_bytes"] = 64 << 30
    elif change == "guard":
        arm["guard"]["blocked"] = True
    elif change == "order":
        data["arms"].reverse()
    with pytest.raises(ValueError):
        gate.check(data)
