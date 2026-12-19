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


def fixture_row(screen):
    task = body()

    def submit(request, call):
        text = (
            '{"operation":"compute","include":[]}'
            if call["step"] == "selection"
            else '{"x":6}'
        )
        call.update(
            input_sha256=screen.fingerprint(request),
            budget=request["max_tokens"],
            mode=request["response_format"]["type"],
            seconds=0.01,
            finish="stop",
            message=dict(role="assistant", content=text),
            usage=dict(prompt_tokens=114, completion_tokens=10),
        )

    return dict(
        screen.evaluate(task, submit),
        id="one",
        fixture_sha256=screen.fingerprint(task),
    )


def test_offline_replay_rejects_extra_requests_and_score_rewrites(screen):
    import check_split_catalogs as check

    row = fixture_row(screen)
    assert check.replay(row, "one", body())["finish"] == "tool_calls"
    row["calls"].append(dict(row["calls"][-1]))
    with pytest.raises(ValueError, match="extra stage"):
        check.replay(row, "one", body())
    row = fixture_row(screen)
    row["tool_calls"][0]["function"]["arguments"] = '{"x":7}'
    with pytest.raises(ValueError, match="edited proposal"):
        check.replay(row, "one", body())
    row = fixture_row(screen)
    row["calls"][-1]["budget"] = 160
    with pytest.raises(ValueError, match="wire stage"):
        check.replay(row, "one", body())


def test_field_decision_excludes_reference_omissions(screen):
    import check_split_catalogs as check

    row = fixture_row(screen)
    answer = {"compute": {"x": [6], "dry": ["", False]}}
    assert check.presence(row, body(), answer) == "admissible_fields"
    answer["compute"]["dry"] = [False]
    assert check.presence(row, body(), answer) == "missing_field"
    assert check.presence(row, body(), {"cancel": {}}) == "wrong_operation"
    assert check.shapes([body()]) == {"json_schema": 10}


def test_closed_selector_does_not_send_after_reference_refusal(screen):
    import check_split_catalogs as check

    def refuse(request, call):
        call.update(
            error="structured_output_refused", seconds=0.1, mode="json_schema"
        )

    row = screen.evaluate(body(), refuse)
    assert len(row["calls"]) == 1
    counts = check.summarize([row])
    assert counts["errors"] == counts["refusals"] == 1
    assert counts["abstained"] == counts["assembled"] == 0


def test_compiled_vocabulary_excludes_invalid_field_sets(screen):
    import compile_tool_choices as choices

    task = body()
    _, table = choices.compile_choices(task)
    assert len(table) == 11
    for invalid in (
        "compute?reason",
        "compute?dry,dry",
        "compute?dry,dates",
        "compute?x",
        "none?dry",
        "cancel?dates",
    ):
        with pytest.raises(ValueError):
            choices.decode(task, json.dumps(dict(operation=invalid)), "stop")
    text = '{"operation":"compute?dates,dry"}'
    with pytest.raises(ValueError, match="Incomplete"):
        choices.decode(task, text, "length")
    assert choices.decode(task, text, "stop") == dict(
        operation="compute", include=["dates", "dry"]
    )
    assert choices.decode(task, '{"operation":"none"}', "stop") == dict(
        operation="none", include=[]
    )


def test_vocabulary_checks_bound_before_expansion(screen):
    import compile_tool_choices as choices

    task = body()
    task["tools"][0]["function"]["parameters"]["properties"].update(
        {f"flag{i}": dict(type="boolean") for i in range(100)}
    )
    with pytest.raises(ValueError, match="enum limit"):
        choices.compile_choices(task)
    for name in ("none", "cancel", "other?dry", "a,b"):
        task = body()
        task["tools"][0]["function"]["name"] = name
        with pytest.raises(ValueError, match="Ambiguous"):
            choices.compile_choices(task)


def test_diagnostic_cannot_qualify_even_with_perfect_proposals(
    screen, monkeypatch, tmp_path
):
    import check_split_catalogs
    import check_tool_accuracy

    (tmp_path / "plan.json").write_text('{"workload":"mac16-bfcl-split-v1"}')
    monkeypatch.setattr(
        check_tool_accuracy, "read_receipt", lambda *args: ("complete", "hash")
    )
    monkeypatch.setattr(
        check_split_catalogs,
        "audit",
        lambda path: dict(
            advance=True,
            score=dict(correct=200),
            negative=dict(proposed=0, count=30),
        ),
    )
    with pytest.raises(ValueError, match="Split diagnostic only. 200/200"):
        check_tool_accuracy.check(tmp_path / "attempts" / "perfect")
