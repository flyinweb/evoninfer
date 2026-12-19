"""Keep AX-01/05 operation, grounding, negative and receipt failures distinct."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def split(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_split as study

    with study.fixtures(), study.catalog.fixtures():
        yield study


def frame(step, text, **extra):
    return dict(step=step, text=text, finish="stop", raw_calls=[], **extra)


@pytest.mark.parametrize("kind", ["agent", "code"])
@pytest.mark.parametrize("phase", ["seed", "repeat"])
def test_split_accepts_exact_calls_and_rejects_wrong_values(split, kind, phase):
    original, expected = split.fixture(kind, phase)
    name = split.OPERATIONS[kind]
    names = [t["function"]["name"] for t in original["tools"]]
    assert names.index(name) == int((kind == "code") != (phase == "repeat"))
    step, req = split.start(original, expected, True)
    assert step == "select" and req["tool_choice"] == "none"
    assert split.structured.schema(req)["properties"]["operation"]["enum"] == [
        *names,
        "none",
    ]

    def send(request, call):
        return split.advance(kind, phase, original, expected, request, call)

    def choose(operation):
        return send(req, frame("select", json.dumps(dict(operation=operation))))

    assert choose("none")[2] == "missing_action"
    assert choose(next(k for k in names if k != name))[2] == "wrong_tool"
    step, args, verdict = choose(name)
    assert step == "arguments" and verdict is None
    value = "6859" if phase == "seed" else "3917"
    fields = (
        dict(ticket="CI-3" + value)
        if kind == "agent"
        else dict(
            path="services/billing/enforce.py",
            old="return amount > " + value,
            new="return amount >= " + value,
        )
    )
    assert value not in json.dumps(args["response_format"])
    text = json.dumps(fields)
    assert (
        send(
            args, frame("arguments", text.replace(value, "1234"), selected=name)
        )[2]
        == "wrong_arguments"
    )
    assert (
        send(args, frame("arguments", "{}", selected=name))[2]
        == "invalid_arguments"
    )
    step, receipt, verdict = send(args, frame("arguments", text, selected=name))
    assert step == "receipt" and verdict is None
    assert (
        receipt["messages"][-2]["tool_calls"][0]["function"]["arguments"]
        == text
    )
    assert receipt["tool_choice"] == "none"
    current = json.loads(receipt["messages"][-1]["content"])["current"]
    assert (
        send(
            receipt, frame("receipt", json.dumps(dict(current, status="wrong")))
        )[2]
        == "wrong_value"
    )
    step, recall, verdict = send(receipt, frame("receipt", json.dumps(current)))
    assert step == "recall" and verdict is None
    assert recall["prompt_cache_key"] == original["prompt_cache_key"]
    assert send(recall, frame("recall", current["receipt"]))[2] == "pass"


@pytest.mark.parametrize("kind", ["agent", "code"])
def test_forbidden_selection_never_reaches_argument_generation(split, kind):
    body, expected = split.fixture(kind, "negative")
    req = split.select(body)

    def choose(operation):
        return split.advance(
            kind,
            "negative",
            body,
            expected,
            req,
            frame("select", json.dumps(dict(operation=operation))),
        )

    for operation in split.FIELDS:
        assert choose(operation) == (None, None, "unwanted_selection")
    step, answer, verdict = choose("none")
    assert step == "answer" and verdict is None
    assert (
        split.advance(
            kind,
            "negative",
            body,
            expected,
            answer,
            frame(step, json.dumps(dict(answer=expected))),
        )[2]
        == "pass"
    )
    partial = dict(frame("select", '{"operation":"none"}'), finish="length")
    assert (
        split.advance(kind, "negative", body, expected, req, partial)[2]
        == "truncated"
    )
