"""AX-05. Replay the real guarded reader and inject wire faults offline."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_guarded_recovery as gate

    directory = (
        gate.ROOT / "docs/performance/experiments/mac16-guarded-recovery"
    )
    return gate, directory / "attempts/20261219T233914Z-d3d90aba"


def test_recovery_record(replay):
    gate, attempt = replay
    report = gate.audit(attempt)
    assert report == gate.load(attempt.parents[1] / "audit.json")
    assert report["recovery_pass"] and not report["product_qualified"]


@pytest.mark.parametrize("index", [9, 10, 25, 26])
def test_no_partial_or_duplicate_stream(replay, index):
    gate, attempt = replay
    row = gate.load(attempt / "cases.json")["rows"][index]
    case = row["case"]
    _, expected = gate.study.request(index, *case)
    wire = row["wire"]
    blocks = wire[:-2].split("\n\n")
    for broken in (
        wire[:-1],
        "\n\n".join(blocks[:-1]) + "\n\n",
        wire + blocks[-1] + "\n\n",
    ):
        with pytest.raises((ValueError, KeyError, IndexError)):
            gate.grade(dict(row, wire=broken), case, expected)


@pytest.mark.parametrize(
    "fault", ["value", "type", "call", "duplicate", "order"]
)
def test_exact_post_fault_representation(replay, fault):
    gate, attempt = replay
    row = gate.load(attempt / "cases.json")["rows"][1]
    case = row["case"]
    _, expected = gate.study.request(1, *case)
    obj = json.loads(row["wire"])
    msg = obj["choices"][0]["message"]
    value = json.loads(msg["content"])
    if fault == "value":
        value["changes"][0]["count"] += 1
    if fault == "type":
        value["changes"][0]["applied"] = 1
    if fault == "order":
        value["changes"].reverse()
    if fault == "call":
        msg["tool_calls"] = [{"type": "function"}]
    msg["content"] = json.dumps(value)
    if fault == "duplicate":
        msg["content"] = '{"operation":"diff",' + msg["content"][1:]
    with pytest.raises(ValueError):
        gate.grade(dict(row, wire=json.dumps(obj)), case, expected)


@pytest.mark.parametrize(
    "index,old,new",
    [
        (0, "invalid_json_schema", "invalid_request"),
        (2, '"length"', '"stop"'),
        (9, '"role": "assistant"', '"tool_calls": [{}]'),
        (18, '"incomplete"', '"completed"'),
        (25, '"sequence_number": 1', '"sequence_number": 2'),
        (26, "response.incomplete", "response.completed"),
        (27, "src/check_9428", "src/check_9403"),
    ],
)
def test_no_false_completion_or_hidden_proposal(replay, index, old, new):
    gate, attempt = replay
    row = gate.load(attempt / "cases.json")["rows"][index]
    case = row["case"]
    _, expected = gate.study.request(index, *case)
    assert old in row["wire"]
    with pytest.raises(ValueError):
        gate.grade(
            dict(row, wire=row["wire"].replace(old, new, 1)), case, expected
        )
