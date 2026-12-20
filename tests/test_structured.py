"""Check output contracts at the chat, Responses and provider boundaries."""

import json
from unittest.mock import Mock

import httpx
import pytest

from evoninfer import api, responses, structured
from evoninfer.engine.backend import LocalBackend
from evoninfer.engine.gguf import GgufBackend
from evoninfer.http import RequestError

ROOT = dict(
    type="object",
    properties={
        "items": {"type": "array", "items": {"type": "integer"}},
        "state": {"type": "string", "enum": ["ok", "error"]},
    },
    required=["items", "state"],
    additionalProperties=False,
)
SPEC = dict(name="result", strict=True, schema=ROOT)
FMT = dict(type="json_schema", json_schema=SPEC)
BODY = dict(
    messages=[dict(role="user", content="Return the result.")],
    response_format=FMT,
)
GOOD = ' { "state": "ok", "items": [1,2] } '


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "~~~",
        chr(96) * 3 + "json\n" + GOOD + "\n" + chr(96) * 3,
        '{"state":"ok","items":[true]}',
        '{"state":"no","items":[]}',
        '{"state":"ok","items":[],"extra":1}',
        '{"state":"ok","state":"error","items":[]}',
        '{"state":"ok","items":[NaN]}',
        '{"state":"ok","items":[1e999]}',
        '{"state":"ok"}',
    ],
)
def test_no_repair_or_coercion(text):
    with pytest.raises(RequestError) as error:
        structured.verify(dict(content=text), "stop", ROOT)
    assert (error.value.status, error.value.code) == (
        502,
        "structured_output_invalid",
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(ROOT, required=["state"]),
        dict(ROOT, additionalProperties=True),
        dict(ROOT, required=["state", "items", "state"]),
        dict(ROOT, **{"$ref": "https://example.org/foo"}),
        dict(
            ROOT,
            properties={
                "state": {"type": "string", "pattern": ".*"},
                "items": {"type": "integer"},
            },
        ),
        dict(ROOT, description="x" * 32769),
        {"type": "array", "items": {"type": "string"}},
    ],
)
def test_invalid_request_before_generation(bad):
    with pytest.raises(RequestError) as error:
        api._normalize(
            dict(
                BODY,
                response_format=dict(FMT, json_schema=dict(SPEC, schema=bad)),
            )
        )
    assert error.value.code == "invalid_json_schema"


def test_disabled_tools_keep_definition_without_permitting_dispatch():
    backend = object.__new__(GgufBackend)
    backend.maximum = 4096
    backend.context = 32768
    backend.effort = "off"
    backend.worker = Mock()
    backend.worker.return_value.json.side_effect = [
        dict(prompt="abc"),
        dict(tokens=[1]),
    ]
    tool = dict(
        type="function",
        function=dict(name="read", parameters={"type": "object"}),
    )
    body = dict(BODY, tools=[tool])
    with pytest.raises(RequestError, match="tool_choice"):
        backend.prepare(body)
    backend.worker.assert_not_called()
    request, _, _ = backend.prepare(dict(body, tool_choice="none"))
    assert request["tools"] == [tool] and request["tool_choice"] == "none"
    assert request["response_format"] == FMT
    with pytest.raises(RequestError):
        structured.verify(
            dict(content=GOOD, tool_calls=[{}]), "tool_calls", ROOT
        )
    assert (
        structured.schema(
            responses.chat_payload(
                dict(
                    input="ok",
                    text=dict(format=dict(type="json_schema", **SPEC)),
                )
            )
        )
        == ROOT
    )


def test_metal_preserves_exact_answer_and_truncation():
    backend = object.__new__(LocalBackend)
    assert backend.visible_content(BODY, dict(content=GOOD), True) == GOOD
    assert backend.visible_content(BODY, dict(content="{"), False) == "{"
    with pytest.raises(RequestError):
        backend.visible_content(BODY, dict(content="invalid"), True)


@pytest.mark.parametrize("route", ["/chat/completions", "/responses"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("answer", [GOOD, '{"private":"do not leak"}'])
def test_contract_over_http(system, route, stream, answer):
    execute = system.backend.execute

    def generate(body):
        assert body["response_format"] == FMT
        result = execute(body)
        result["choices"][0]["message"]["content"] = answer
        return result

    system.backend.execute = Mock(side_effect=generate)
    body = (
        BODY
        if route == "/chat/completions"
        else dict(
            input="Return the result.",
            text=dict(format=dict(type="json_schema", **SPEC)),
        )
    )
    reply = httpx.post(
        system.url + route,
        headers={"Authorization": "Bearer " + system.key},
        json=dict(body, stream=stream),
        trust_env=False,
    )
    system.backend.execute.assert_called_once()
    if answer != GOOD:
        assert reply.status_code == (200 if stream else 502)
        assert (
            "structured_output_invalid" in reply.text
            and "do not leak" not in reply.text
        )
        assert "response.completed" not in reply.text
    else:
        assert reply.status_code == 200 and json.dumps(GOOD) in reply.text


def test_strict_generation_skips_numerical_retry(monkeypatch):
    from evoninfer.engine.backend import NonFiniteGeneration
    from evoninfer.vendor.qwen4_adapter import Qwen4Backend

    backend = object.__new__(LocalBackend)
    backend.use_draft = True
    run = Mock(side_effect=NonFiniteGeneration())
    monkeypatch.setattr(Qwen4Backend, "execute", run)
    with pytest.raises(NonFiniteGeneration):
        backend.execute(dict(payload=BODY, tools=[]))
    run.assert_called_once()


@pytest.mark.parametrize("route", ["/chat/completions", "/responses"])
@pytest.mark.parametrize("stream", [True, False])
def test_sdk_keeps_incomplete_output_distinct(system, route, stream):
    """Give each route its own slot so a live stream cannot block the other."""
    from openai import OpenAI

    original = system.backend.execute

    def incomplete(body):
        result = original(body)
        result["choices"][0].update(
            finish_reason="length",
            message=dict(role="assistant", content='{"items":'),
        )
        return result

    system.backend.execute = Mock(side_effect=incomplete)
    with OpenAI(
        base_url=system.url, api_key=system.key, max_retries=0, timeout=5
    ) as client:
        if route == "/chat/completions":
            chat = client.chat.completions.create(
                model="qwen4-35b-a3b", **BODY, stream=stream
            )
            if stream:
                assert [
                    c.choices[0].finish_reason
                    for c in chat
                    if c.choices and c.choices[0].finish_reason
                ] == ["length"]
            else:
                assert chat.choices[0].finish_reason == "length"
        else:
            response = client.responses.create(
                model="qwen4-35b-a3b",
                input="Report.",
                store=False,
                text=dict(format=dict(type="json_schema", **SPEC)),
                stream=stream,
            )
            if stream:
                events = [e.type for e in response]
                assert (
                    "response.completed" not in events
                    and events[-1] == "response.incomplete"
                )
            else:
                assert response.status == "incomplete"
                reason = response.incomplete_details.reason
                assert reason == "max_output_tokens"
    system.backend.execute.assert_called_once()


def test_invalid_schema_rejected_before_admission(system):
    system.backend.prepare = Mock(
        side_effect=AssertionError("Should never prepare")
    )
    body = dict(
        input="answer",
        text=dict(format=dict(type="json_schema", **dict(SPEC, strict=False))),
    )
    reply = httpx.post(
        system.url + "/responses",
        headers={"Authorization": "Bearer " + system.key},
        json=body,
        trust_env=False,
    )
    assert (
        reply.status_code == 400
        and reply.json()["error"]["code"] == "invalid_json_schema"
    )
    system.backend.prepare.assert_not_called()


def test_bound_nested_values_and_schema_changes():
    import copy

    properties = copy.deepcopy(ROOT["properties"])
    properties["extra"] = dict(
        type="object",
        properties={
            "flag": {"type": "boolean"},
            "n": {"type": "number"},
            "none": {"type": "null"},
        },
        required=["flag", "n", "none"],
        additionalProperties=False,
    )
    root = dict(ROOT, properties=properties, required=list(properties))
    payload = dict(
        BODY, response_format=dict(FMT, json_schema=dict(SPEC, schema=root))
    )
    value = dict(json.loads(GOOD), extra=dict(flag=True, n=0.125, none=None))
    message = dict(content=json.dumps(value))
    structured.verify(message, "stop", structured.schema(payload))
    properties["extra"]["properties"]["flag"]["type"] = "string"
    with pytest.raises(RequestError, match="contract"):
        structured.verify(message, "stop", structured.schema(payload))
    for _ in range(9):
        properties["extra"] = dict(type="array", items=properties["extra"])
    with pytest.raises(RequestError, match="nested"):
        structured.schema(payload)


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize(
    "extra", [{"function_call": {"name": "unexpected"}}, {"tool_calls": [{}]}]
)
def test_no_dispatch_even_with_partial_contract(finish, extra):
    with pytest.raises(RequestError) as error:
        structured.verify(dict(content=GOOD, **extra), finish, ROOT)
    assert error.value.code == "structured_output_invalid"


@pytest.mark.parametrize("route", ["/chat/completions", "/responses"])
@pytest.mark.parametrize("stream", [True, False])
def test_strict_rejects_unverified_second_choice(system, route, stream):
    execute = system.backend.execute

    def generate(body):
        result = execute(body)
        result["choices"][0]["message"]["content"] = GOOD
        result["choices"].append(
            dict(
                index=1,
                message=dict(role="assistant", content="unverified"),
                finish_reason="stop",
            )
        )
        return result

    system.backend.execute = Mock(side_effect=generate)
    body = (
        BODY
        if route == "/chat/completions"
        else dict(
            input="Return the result.",
            text=dict(format=dict(type="json_schema", **SPEC)),
        )
    )
    reply = httpx.post(
        system.url + route,
        headers={"Authorization": "Bearer " + system.key},
        json=dict(body, stream=stream),
        trust_env=False,
    )
    system.backend.execute.assert_called_once()
    assert reply.status_code == (200 if stream else 502)
    assert "structured_output_invalid" in reply.text
    assert (
        "unverified" not in reply.text
        and "response.completed" not in reply.text
    )


@pytest.mark.parametrize(
    "invalid",
    [
        dict(index=1, delta=dict(content=GOOD)),
        dict(index=False, delta=dict(content=GOOD)),
        dict(index=0, delta=dict(content=[GOOD])),
        dict(index=0, delta=dict(tool_calls=[{}])),
        dict(index=0, delta=dict(function_call=dict(name="unexpected"))),
        dict(index=0, delta=dict(content=" ")),
    ],
)
def test_strict_reader_rejects_ambiguous_stream(invalid):
    from evoninfer.engine.gguf import collect

    def frame(choice):
        return (
            b"data: "
            + json.dumps(dict(id="id", created=1, choices=[choice])).encode()
        )

    valid = dict(index=0, delta=dict(content=GOOD), finish_reason="stop")
    events = [frame(valid), frame(invalid)]
    if invalid["delta"].get("content") != " ":
        events.reverse()
    with pytest.raises(RequestError) as error:
        collect([*events, b"data: [DONE]"], None, constrained=True)
    assert error.value.code == "structured_output_invalid"


def test_strict_reader_preserves_usage_after_stop():
    from evoninfer.engine.gguf import collect

    usage = dict(prompt_tokens=9, completion_tokens=4, total_tokens=13)
    valid = dict(index=0, delta=dict(content=GOOD), finish_reason="stop")
    events = [
        dict(id="example", created=1, choices=[valid]),
        dict(id="example", created=1, choices=[], usage=usage),
    ]
    lines = [b"data: " + json.dumps(event).encode() for event in events]
    result = collect([*lines, b"data: [DONE]"], None, constrained=True)
    structured.verify_result(result, ROOT)
    assert result["usage"] == usage
    assert result["choices"][0]["message"]["content"] == GOOD


@pytest.mark.parametrize("route", ["/chat/completions", "/responses"])
@pytest.mark.parametrize("stream", [True, False])
def test_refusal_cannot_become_a_verified_receipt(system, route, stream):
    execute = system.backend.execute

    def generate(body):
        result = execute(body)
        result["choices"][0]["message"].update(
            content=GOOD, refusal="private refusal"
        )
        return result

    system.backend.execute = Mock(side_effect=generate)
    body = (
        BODY
        if route == "/chat/completions"
        else dict(
            input="Return the result.",
            text=dict(format=dict(type="json_schema", **SPEC)),
        )
    )
    reply = httpx.post(
        system.url + route,
        headers={"Authorization": "Bearer " + system.key},
        json=dict(body, stream=stream),
        trust_env=False,
    )
    system.backend.execute.assert_called_once()
    assert reply.status_code == (200 if stream else 502)
    assert "structured_output_refused" in reply.text
    assert (
        "private refusal" not in reply.text
        and json.dumps(GOOD) not in reply.text
    )
    assert "response.completed" not in reply.text


def test_reader_cannot_discard_refusal_before_valid_json():
    from evoninfer.engine.gguf import collect

    choices = [
        dict(index=0, delta=dict(refusal="declined")),
        dict(index=0, delta=dict(content=GOOD), finish_reason="stop"),
    ]
    lines = [
        b"data: " + json.dumps(dict(id="id", created=1, choices=[c])).encode()
        for c in choices
    ]
    with pytest.raises(RequestError) as error:
        collect([*lines, b"data: [DONE]"], None, constrained=True)
    assert error.value.code == "structured_output_refused"
    structured.verify(dict(content=GOOD, refusal=None), "stop", ROOT)


@pytest.mark.parametrize("parallel", [False, True, None])
def test_gguf_passes_explicit_call_limit_through_template_and_reader(parallel):
    backend = object.__new__(GgufBackend)
    backend.maximum = 4096
    backend.context = 32768
    backend.effort = "off"
    backend.reader = None
    backend.worker = Mock()
    backend.worker.return_value.json.side_effect = [
        dict(prompt="abc"),
        dict(tokens=[1]),
    ]
    body = dict(
        input="Read one file",
        tools=[
            dict(type="function", name="read", parameters=dict(type="object"))
        ],
    )
    if parallel is not None:
        body["parallel_tool_calls"] = parallel
    request, _, _ = backend.prepare(responses.chat_payload(body))
    template = backend.worker.return_value.json.call_args_list[0].args[1]
    for wire in (template, request):
        assert wire.get("parallel_tool_calls") is parallel
        assert ("parallel_tool_calls" in wire) is (parallel is not None)


def test_single_reader_reassembles_one_call_without_dropping_others():
    from evoninfer.engine.gguf import collect

    def event(parts, finish=None):
        choice = dict(
            index=0, delta=dict(tool_calls=parts), finish_reason=finish
        )
        return (
            b"data: "
            + json.dumps(dict(id="id", created=1, choices=[choice])).encode()
        )

    begin = dict(index=0, id="a", function=dict(name="read", arguments='{"k":'))
    end = dict(index=0, function=dict(arguments="1}"))
    done = b"data: [DONE]"
    ok = [event([begin]), event([end], "tool_calls"), done]
    (call,) = collect(ok, None, single=True)["choices"][0]["message"][
        "tool_calls"
    ]
    assert call["function"]["arguments"] == '{"k":1}'
    for more in (
        [dict(begin, index=1, id="b")],
        [dict(begin, id="b")],
        [dict(end, index=False)],
        [end, end],
    ):
        with pytest.raises(RequestError):
            collect(
                [event([begin]), event(more, "tool_calls"), done],
                None,
                single=True,
            )
    for reason in ("length", "stop", "function_call"):
        with pytest.raises(RequestError):
            collect([event([begin], reason), done], None, single=True)
    with pytest.raises(RequestError):
        collect([event([], "tool_calls"), done], None, single=True)
