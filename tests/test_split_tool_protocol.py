"""Regression coverage for private split-stage tool selection and exact omission."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_split_catalogs

    return screen_split_catalogs


def body():
    params = dict(
        type="object",
        required=["x"],
        properties={
            "x": dict(type="integer", maximum=100),
            "dry": dict(type="boolean", default=True),
            "dates": dict(
                type="array", items=dict(type="string", format="date")
            ),
            "tag": dict(type="null"),
        },
    )
    other = dict(
        type="object", required=[], properties={"reason": dict(type="string")}
    )
    return dict(
        messages=[dict(role="user", content="Compute six.")],
        tools=[
            dict(type="function", function=dict(name=name, parameters=props))
            for name, props in [("compute", params), ("cancel", other)]
        ],
        max_tokens=160,
    )


def measure(screen, decision, text, finish="stop"):
    requests = []

    def send(request, call):
        requests.append(request)
        call.update(
            usage=dict(completion_tokens=12),
            finish="stop" if len(requests) == 1 else finish,
            message=dict(
                content=json.dumps(decision) if len(requests) == 1 else text
            ),
        )

    result = screen.evaluate(body(), send)
    return result, requests


@pytest.mark.parametrize(
    "include,text",
    [
        ([], '{ "x" : 6 }'),
        (["dry"], '{"x":6,"dry":false}'),
        (["tag"], '{"tag":null,"x":6}'),
        (["dates"], '{"x":6,"dates":["2024-02-29"]}'),
    ],
)
def test_selection_preserves_omissions_nulls_and_argument_bytes(
    screen, include, text
):
    decision = dict(operation="compute", include=include)
    row, requests = measure(screen, decision, text)
    assert [r["max_tokens"] for r in requests] == [160, 148]
    assert all(r["tool_choice"] == "none" for r in requests)
    schema = screen.structured.schema(requests[1])
    assert set(schema["required"]) == set(include) | {"x"}
    assert row["tool_calls"][0]["function"] == dict(
        name="compute", arguments=text
    )


@pytest.mark.parametrize(
    "include,text",
    [
        ([], '{"x":6,"dry":true}'),
        ([], '{"x":true}'),
        ([], '{"x":6,"x":6}'),
        ([], '{"x":101}'),
        (["dry"], '{"x":6}'),
        (["dry"], '{"x":6,"dry":null}'),
        (["dates"], '{"x":6,"dates":["2023-02-29"]}'),
    ],
)
def test_no_coercion_repair_or_generated_defaults(screen, include, text):
    row, requests = measure(
        screen, dict(operation="compute", include=include), text
    )
    assert row["failure"] == "arguments" and not row["tool_calls"]
    assert len(requests) == 2


@pytest.mark.parametrize("include", [["x"], ["reason"], ["dry", "dry"]])
def test_wrong_flag_cannot_change_the_selected_operation(screen, include):
    row, requests = measure(
        screen, dict(operation="compute", include=include), ""
    )
    assert row["failure"] == "selection" and len(requests) == 1
    assert (
        json.loads(row["calls"][0]["message"]["content"])["operation"]
        == "compute"
    )
    assert not row["tool_calls"]


def test_partial_and_none_never_dispatch(screen):
    row, requests = measure(screen, dict(operation="none", include=[]), "")
    assert row["abstained"] and len(requests) == 1
    truncated, _ = measure(
        screen, dict(operation="compute", include=[]), '{"x":6}', "length"
    )
    assert truncated["failure"] == "truncated" and not truncated["tool_calls"]


def test_variable_nested_argument_uses_json_plus_exact_validation(screen):
    original = body()
    root = original["tools"][0]["function"]["parameters"]
    root["properties"]["options"] = dict(
        type="object", properties={"port": dict(type="integer")}
    )
    choice = dict(operation="compute", include=["options"])
    wire = screen.protocol.arguments(original, choice, 128)
    assert wire["response_format"] == {"type": "json_object"}
    for text in (
        '{"x":6,"options":{"port":false}}',
        '{"x":6,"options":{"other":0}}',
    ):
        with pytest.raises(ValueError):
            screen.protocol.proposal(original, choice, text)
    raw = '{"x":6,"options":{}}'
    assert (
        screen.protocol.proposal(original, choice, raw)["function"]["arguments"]
        == raw
    )
