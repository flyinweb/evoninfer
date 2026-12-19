"""A relevance screen cannot issue commands or rewrite model answers."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from evoninfer.http import RequestError


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import frozen_relevance

    return frozen_relevance


@pytest.fixture
def body():
    return dict(
        model="local",
        messages=[dict(role="user", content="Who owns issue 718?")],
        tools=[
            dict(
                type="function",
                function=dict(
                    name="owner",
                    description="Look up the owner of an issue.",
                    parameters={"type": "object"},
                ),
            )
        ],
        max_tokens=160,
    )


def test_no_side_effects_or_mutation(screen, body):
    saved = deepcopy(body)
    payload = screen.request(body)
    assert (
        body == saved and "tools" not in payload and payload["max_tokens"] == 80
    )
    result = dict(
        requested="Who owns",
        capability="owner of an issue",
        decision="supported",
    )
    for decision in ("supported", "mismatch", "missing"):
        result["decision"] = decision
        assert screen.assess(body, dict(content=json.dumps(result)), "stop")[
            "permit"
        ] == (decision == "supported")
    result.update(decision="supported", requested="delete")
    assert screen.assess(
        body, dict(content=json.dumps(result)), "stop"
    ) == dict(raw="supported", grounded=False, permit=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("tool_choice", "none"),
        ("tool_choice", "required"),
        ("parallel_tool_calls", False),
        ("max_tokens", 127),
        ("response_format", {"type": "json_object"}),
        ("tools", []),
    ],
)
def test_explicit_contracts(screen, body, field, value):
    assert screen.request(dict(body, **{field: value})) is None


@pytest.mark.parametrize(
    "text,finish",
    [
        ("{}", "stop"),
        (
            '{"requested":"Who","requested":"Who","capability":"owner","decision":"supported"}',
            "stop",
        ),
        (
            '{"requested":"Who","capability":"owner","decision":"supported"}',
            "length",
        ),
    ],
)
def test_invalid_cannot_authorize(screen, body, text, finish):
    with pytest.raises((ValueError, RequestError)):
        screen.assess(body, dict(content=text), finish)
