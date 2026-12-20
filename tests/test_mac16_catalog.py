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
    engine._preserve_plain_catalog = True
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


def test_unexpected_tool_invalidates_the_checkpoint(catalog, monkeypatch):
    import io
    import threading

    engine = backend()
    engine.store = None
    engine.lock = threading.Lock()
    engine.failures = 0
    monkeypatch.setattr(gguf, "prompt_length", lambda *_: 28000)
    transport = Mock()
    monkeypatch.setattr(gguf, "LocalConnection", lambda *_: transport)
    body = receipt(catalog, False)
    plan = engine.prepare_scoped(body, "reader")
    worker = engine.worker.return_value
    worker.prefix_scope = plan[2]

    def stream(delta, finish):
        choice = dict(index=0, delta=delta, finish_reason=finish)
        frame = dict(id="test", created=1, choices=[choice])
        response = io.BytesIO(
            b"data: " + json.dumps(frame).encode() + b"\n\ndata: [DONE]\n\n"
        )
        response.status = 200
        return response

    transport.getresponse.side_effect = [
        stream(dict(tool_calls=[dict(index=0)]), "tool_calls"),
        stream(dict(content="done"), "stop"),
    ]
    with pytest.raises(RequestError, match="disabled"):
        engine.execute(plan)
    assert worker.prefix_scope is None
    assert not engine.active and engine.failures == 1
    answer = engine.execute(engine.prepare_scoped(body, "reader"))
    assert answer["choices"][0]["message"]["content"] == "done"
    assert worker.prefix_scope == plan[2]
    requests = [json.loads(c.args[2]) for c in transport.request.call_args_list]
    assert [request["cache_prompt"] for request in requests] == [True, False]
    assert all(request["tool_choice"] == "none" for request in requests)


def test_each_session_keeps_the_catalog_and_invalidates_the_answer(catalog):
    for kind in ("agent", "code"):
        initial, _ = catalog.fixture(kind, "seed")
        edited, _ = catalog.fixture(kind, "repeat")
        negative, expected = catalog.fixture(kind, "negative")
        assert initial["tools"] == edited["tools"] == negative["tools"]
        assert initial["messages"][0] == edited["messages"][0]
        assert initial["messages"][1] != edited["messages"][1]
        question = edited["messages"][-1]["content"].split("End of snapshot.")[
            -1
        ]
        assert all(
            t["function"]["name"] not in question for t in edited["tools"]
        )
        assert expected not in initial["messages"][-1]["content"]


def test_cache_gate_never_credits_unreached_receipts(catalog):
    import check_mac16_catalog as gate

    job = dict(
        initial="one",
        phase="seed",
        structure=True,
        common_prefix=[-1, 27880],
        cached=[0, 27880],
    )
    failed = dict(job, structure=None, common_prefix=[-1], cached=[0])
    assert not gate.pair([failed], [failed])["passed"]
    assert not gate.pair([job], [failed])["passed"]
    assert gate.pair([dict(job, structure=False)], [job])["passed"]
    assert not gate.pair([job], [dict(job, cached=[0, 0])])["passed"]
    assert not gate.pair([job], [dict(job, common_prefix=[-1, 27881])])[
        "passed"
    ]
    with pytest.raises(ValueError, match="Different tasks"):
        gate.pair([job], [dict(job, initial="changed")])


def test_reviewed_catalog_keeps_unreached_code_receipts_out_of_denominator(
    catalog,
):
    import check_mac16_catalog as gate

    path = gate.STUDY / "attempts/20261219T110305Z-ce0c9acd"
    report = gate.audit(path)
    assert report["pairs"] == {
        "agent": {"matched": [27888, 27890], "passed": True},
        "code": {"matched": [], "passed": False},
    }
    for key, counts in report["counts"].items():
        assert counts["selected"] == counts["arguments"] == 2
        assert counts["wrong_tool"] == 2
        assert counts["correct_negatives"] == 2
        assert not counts["raw_negative_calls"] and not counts["truncated"]
        assert counts["receipts"] == 2
        assert counts["exact"] == (2 if key == "strict" else 1)
        for kind, segment in report["results"][key].items():
            assert segment["including_seed"]["tok_s"] is None
            assert (segment["cumulative_edit"]["tok_s"] is not None) == (
                kind == "agent"
            )
            assert all(hit["cached"] == 10830 for hit in report["edits"][kind])
    assert not report["keep_catalog"]
    assert not report["complete_candidate"]


def test_plain_catalog_stays_experimental_but_schema_is_required(
    catalog, monkeypatch
):
    engine = backend()
    del engine._preserve_plain_catalog
    monkeypatch.setattr(gguf, "prompt_length", lambda *_: 28000)
    assert "tools" not in engine.prepare(receipt(catalog, False))[0]
    strict = receipt(catalog, True)
    request = engine.prepare(strict)[0]
    assert request["tools"] == strict["tools"]
    assert request["tool_choice"] == "none"
    assert request["response_format"] == strict["response_format"]
