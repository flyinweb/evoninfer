"""Check that committed text crosses both sockets while inference is still running."""

import io
import json
import threading
from types import SimpleNamespace

import pytest
from test_studio import login

from evoninfer.engine.text_stream import CommittedText
from evoninfer.vendor.coding_multiturn import NativeSession, ProtocolError


@pytest.mark.parametrize("route", ["chat/completions", "responses"])
def test_text_precedes_completion_through_studio(system, monkeypatch, route):
    release = threading.Event()
    execute = system.backend.execute
    monkeypatch.setattr(
        system.backend, "stream_plan", lambda p, emit: (p, emit), raising=False
    )

    def generate(plan):
        body, emit = plan
        emit("content", "4")
        if not release.wait(3):
            raise RuntimeError("No client observed the partial answer")
        return execute(body)

    monkeypatch.setattr(system.backend, "execute", generate)
    payload = {"stream": True}
    if route == "responses":
        payload["input"] = "Question"
    else:
        payload.update(
            messages=[{"role": "user", "content": "Question"}],
            stream_options={"include_usage": True},
        )
    events, pieces = [], []
    with (
        login(system) as client,
        client.stream(
            "POST", "/api/playground/" + route, json=payload
        ) as response,
    ):
        assert response.status_code == 200
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            events.append(event)
            if route == "responses":
                delta = (
                    event.get("delta")
                    if event.get("type") == "response.output_text.delta"
                    else None
                )
            else:
                delta = (
                    (event.get("choices") or [{}])[0]
                    .get("delta", {})
                    .get("content")
                )
            if delta:
                pieces.append(delta)
                if not release.is_set():
                    assert delta == "4"
                    release.set()
    assert pieces == ["4", "2"]
    if route == "responses":
        assert [e["sequence_number"] for e in events] == list(
            range(len(events))
        )
        assert events[0]["response"]["id"] == events[-1]["response"]["id"]
        assert events[-1]["response"]["output"][0]["content"][0]["text"] == "42"
        assert len({e["item_id"] for e in events if "item_id" in e}) == 1
    else:
        assert len({e["id"] for e in events}) == 1
        assert events[-1]["usage"]["completion_tokens"] == 2


def test_native_frames_are_delivered_and_reconciled():
    def transport(ids):
        s = NativeSession(["fixture"])
        frames = [{"id": 7, "delta": t, "eos": False} for t in [8, 9]] + [
            {"id": 7, "tokens": ids}
        ]
        frames[0]["source"] = "lookup"
        frames[0]["experts"] = list(range(8))
        s.process = SimpleNamespace(
            poll=lambda: None,
            stdin=io.StringIO(),
            stdout=io.StringIO("\n".join(map(json.dumps, frames)) + "\n"),
        )
        return s

    seen = []
    request = {"id": 7, "tokens": [3], "max_tokens": 2}
    s = transport([8, 9])
    sources = []
    result = s.request(
        request,
        on_token=seen.append,
        on_source=lambda *args: sources.append(args),
    )
    assert result["tokens"] == seen == [8, 9]
    assert sources == [("lookup", list(range(8))), (None, None)]
    assert json.loads(s.process.stdin.getvalue())["stream"]
    with pytest.raises(ProtocolError):
        transport([9, 8]).request(request, on_token=seen.append)


def test_qwen_stream_decodes_utf8_and_defers_tool_syntax():
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.BPE(
            vocab={"<0xE4>": 0, "<0xBD>": 1, "<0xA0>": 2}, merges=[]
        )
    )
    tokenizer.decoder = tokenizers.decoders.ByteFallback()
    parts = []
    text = CommittedText(
        SimpleNamespace(backend_tokenizer=tokenizer),
        [],
        True,
        lambda f, v: parts.append((f, v)),
    )
    for token in [0, 1, 2]:
        text.token(token)
    for c in "</think>hello<tool_call>private XML</tool_call>":
        if not text.deferred:
            text.feed(c)
    assert "".join(v for f, v in parts if f == "reasoning_content") == "你"
    assert "".join(v for f, v in parts if f == "content") == "hello"


def test_saved_session_rejects_stale_and_cross_endpoint_writes(system):
    session = {
        "user": "studio-00000000-0000-4000-8000-000000000001",
        "turns": [],
        "options": {},
    }
    route = "/api/playground/session"
    with login(system) as c:
        data = c.get(route).json()
        assert data["session"] is None
        body = {**data, "session": session}
        assert (
            c.put(
                route, json={**body, "endpoint": "https://elsewhere.invalid/v1"}
            ).status_code
            == 409
        )
        assert c.put(route, json=body).json() == {"revision": 1}
        assert c.put(route, json=body).status_code == 409
        assert c.get(route).json()["session"] == session
