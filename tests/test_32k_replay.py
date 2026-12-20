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


@pytest.mark.parametrize(
    "change",
    [
        "reader",
        "missing",
        "old",
        "new",
        "agent",
        "omit",
        "digest",
        "recall",
        "cold",
    ],
)
def test_reject_changed_iq2_controls(matrix, change):
    gate, data = matrix
    arm = data["arms"][3]
    control = arm["indentation_control"]["calls"]
    agent, edit = arm["cases"]
    if change == "reader":
        arm["startup"]["active"]["prompt_microbatch"] = 128
    elif change == "missing":
        del arm["indentation_control"]
    elif change in ("old", "new"):
        args = control[0]["arguments"]
        args[change] = args[change].lstrip()
    elif change == "agent":
        agent["calls"][0]["prompt"] += 1
    elif change == "omit":
        edit["calls"][0]["arguments"]["new"] = control[0]["arguments"]["new"]
    elif change == "digest":
        control[0]["input_sha256"] = edit["calls"][0]["input_sha256"]
    elif change == "recall":
        control[2]["answer"] = "stale"
    elif change == "cold":
        edit["calls"][0]["cached"] = 1
    with pytest.raises(ValueError):
        gate.check(data)


def test_reader_revision_cannot_be_substituted_for_measured_source(matrix):
    gate, _ = matrix
    measured = gate.load(gate.ATTEMPT / "receipt.json")["inputs_sha256"][
        "gguf.py"
    ]
    current = gate.sha(gate.ROOT / "src/evoninfer/engine/gguf.py")
    assert current != measured
    for pair in ((current, current), (measured, "0" * 64), (current, measured)):
        with pytest.raises(ValueError, match="GGUF reader"):
            gate.check_reader(*pair)


def test_metal_schema_revision_is_distinct_from_historical_backend(matrix):
    gate, _ = matrix
    measured = gate.load(gate.ATTEMPT / "receipt.json")["inputs_sha256"][
        "backend"
    ]
    current = gate.sha(gate.ROOT / "src/evoninfer/engine/backend.py")
    assert current != measured
    for pair in ((current, current), (measured, "0" * 64), (current, measured)):
        with pytest.raises(ValueError, match="Metal backend"):
            gate.check_backend(*pair)


def test_current_reader_matches_guarded_service_and_rejects_old_pin(matrix):
    gate, _ = matrix
    service = gate.STUDY.parent / "mac16-adaptive-stability"
    receipt = service / "attempts/20261220T051711Z-1ce03d72/receipt.json"
    assert gate.load(service / "review.json")["attempts"][
        receipt.parent.name
    ] == gate.sha(receipt)
    measured = gate.load(gate.ATTEMPT / "receipt.json")["inputs_sha256"][
        "gguf.py"
    ]
    gate.check_reader(measured, gate.load(receipt)["inputs_sha256"]["gguf.py"])
    with pytest.raises(ValueError, match="GGUF reader"):
        gate.check_reader(
            measured,
            "0490f87018656892af5a12cff6ed5bc3dd267ca5b1c70630e4bffb93311bd7ba",
        )
