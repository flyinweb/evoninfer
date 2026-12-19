"""Exercise disabled dispatch, exact catalog order and full output reserve."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from evoninfer.engine import gguf
from evoninfer.http import RequestError


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_catalog as study

    with study.fixtures():
        yield study


def receipt(study, strict):
    body, _ = study.fixture("agent", "seed")
    operation = dict(
        name="read_ci_run",
        arguments=json.dumps({"ticket": "CI-3" + study.OPERANDS[0][0]}),
    )
    call = dict(
        step="action",
        text="",
        finish="tool_calls",
        raw_calls=[dict(id="test", type="function", function=operation)],
    )
    answer, verdict = study.nested.advance(
        "agent", "seed", body, call, strict, None
    )
    assert verdict is None
    return answer


def backend():
    engine = object.__new__(gguf.GgufBackend)
    engine.maximum = 4096
    engine.context = 32768
    engine.expert_mib = 0
    engine.effort = "off"
    engine.reader = None
    engine.worker = Mock()
    return engine


def test_stable_tool_order_and_scope(catalog, monkeypatch):
    engine = backend()
    monkeypatch.setattr(gguf, "prompt_length", lambda *_: 28672)
    requests = []
    for strict in (False, True):
        body = receipt(catalog, strict)
        body["tools"].reverse()
        before = json.dumps(body)
        req, _, scope = engine.prepare_scoped(body, "id1")
        assert req["tools"] == body["tools"]
        assert req["tool_choice"] == "none" and req["max_tokens"] == 4096
        assert scope != engine.prepare_scoped(body, "id2")[2]
        assert json.dumps(body) == before
        requests.append(req)
    assert requests[1] == dict(
        requests[0], response_format=catalog.nested.FORMAT
    )


def test_optional_catalog_never_displaces_the_reserve(catalog, monkeypatch):
    engine = backend()
    monkeypatch.setattr(
        gguf, "prompt_length", lambda _, req: 28673 if "tools" in req else 28500
    )
    req, _, _ = engine.prepare(receipt(catalog, False))
    assert (
        "tools" not in req
        and req["tool_choice"] == "none"
        and req["max_tokens"] == 4096
    )
    with pytest.raises(gguf.qwen4_adapter.ContextLengthExceeded):
        engine.prepare(receipt(catalog, True))
    monkeypatch.setattr(gguf, "prompt_length", lambda *_: 28673)
    with pytest.raises(gguf.qwen4_adapter.ContextLengthExceeded):
        engine.prepare(receipt(catalog, False))


def test_preservation_only_applies_to_explicit_scoped_tool_returns(
    catalog, monkeypatch
):
    engine = backend()
    monkeypatch.setattr(gguf, "prompt_length", lambda *_: 27500)
    body = receipt(catalog, False)
    unscoped = dict(body)
    del unscoped["prompt_cache_key"]
    assert "tools" not in engine.prepare(unscoped)[0]
    assert (
        "tools"
        not in engine.prepare(dict(body, messages=body["messages"][:2]))[0]
    )
    with pytest.raises(ValueError, match="duplicate function"):
        engine.prepare(dict(body, tools=body["tools"] * 2))


@pytest.mark.parametrize(
    "choice",
    [
        dict(delta=dict(tool_calls=[{}])),
        dict(delta=dict(function_call={"name": "write"})),
        dict(delta={}, finish_reason="tool_calls"),
        dict(delta={}, finish_reason="function_call"),
    ],
)
def test_no_disabled_call_is_published(choice):
    emit = Mock()
    frame = dict(id="id", created=1, choices=[choice])
    with pytest.raises(RequestError) as caught:
        gguf.collect(
            [b"data: " + json.dumps(frame).encode()], emit, disabled=True
        )
    assert caught.value.code == "unexpected_tool_call"
    emit.assert_not_called()
