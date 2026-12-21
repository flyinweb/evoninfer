"""Public SDK and request-level telemetry contracts on real HTTP sockets."""

import concurrent.futures
import http.client
import json
import re
import threading

import httpx
import pytest
from openai import OpenAI

from evoninfer import keys, telemetry
from evoninfer.config import MODEL

CHAT = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Give a number."}],
}
TOOL = {
    "type": "function",
    "function": {
        "name": "read_receipt",
        "parameters": {"type": "object", "properties": {}},
    },
}


def headers(system, **extra):
    return {"Authorization": "Bearer " + system.key, **extra}


def sdk(system):
    return OpenAI(
        base_url=system.url, api_key=system.key, max_retries=0, timeout=5
    )


def record(system, key):
    # HTTP delivery can precede accounting. Use the owner's trace endpoint,
    # which waits for this specific handler to finish recording.
    response = httpx.get(
        f"{system.url[:-3]}/nano/traces/{key}", headers=headers(system)
    )
    assert response.is_success, response.text
    trace = response.json()
    assert trace["id"] == key
    return trace


def test_models_and_health(system):
    client = sdk(system)
    assert [r.id for r in client.models.list()] == [MODEL]
    assert client.models.retrieve(MODEL).id == MODEL
    assert httpx.get(system.url + "/models").status_code == 401
    assert httpx.get(system.url[:-3] + "/health").json()["status"] == "ok"
    assert system.store.rows("traces") == []


def test_live_activity_is_owner_only_and_tracks_admitted_requests(
    system, monkeypatch
):
    url = system.url[:-3] + "/evoninfer/activity"
    key = keys.issue(system.store, "Test client")["key"]
    assert httpx.get(url).status_code == 401
    assert (
        httpx.get(url, headers={"Authorization": "Bearer " + key}).status_code
        == 403
    )
    admitted = threading.Event()
    gate = system.backend.gate

    def acquire(_payload):
        if not gate.acquire(blocking=False):
            admitted.set()
            return gate.acquire(timeout=4)
        return True

    monkeypatch.setattr(gate, "acquire_for", acquire, raising=False)
    original = system.backend.execute

    def process(payload):
        m = telemetry.ACTIVE.get()
        if m:
            m.slot = 0
            m.committed("target")
            m.committed("draft", list(range(8)))
        return original(payload)

    monkeypatch.setattr(system.backend, "execute", process)

    def send(override):
        return httpx.post(
            system.url + "/chat/completions",
            json=CHAT,
            headers=headers(system, **{"X-Evoninfer-Trace": override}),
        )

    def active():
        return httpx.get(url, headers=headers(system)).json()["items"]

    system.store.set("tracing", False)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        system.backend.resume.clear()
        try:
            first = pool.submit(send, "on")
            assert system.backend.entered.wait(3)
            second = pool.submit(send, "on")
            assert admitted.wait(3)
            running, waiting = active()
            assert set(running) == {
                "id",
                "phase",
                "slot",
                "elapsed_ms",
                "queue_ms",
                "committed",
                "token_path",
                "expert_path",
            }
            assert running["phase"] == "inference" and running["slot"] == 0
            assert running["committed"] == 2 and running["token_path"] == "TD"
            assert running["expert_path"] == [None, list(range(8))]
            assert waiting["phase"] == "queue" and waiting["queue_ms"] is None
            assert waiting["slot"] is None and waiting["committed"] is None
        finally:
            system.backend.resume.set()
        for job, snapshot in [(first, running), (second, waiting)]:
            response = job.result()
            assert response.headers["X-Request-ID"] == snapshot["id"]
            trace = record(system, snapshot["id"])
            assert trace["token_path"] == "TD"
            assert trace["expert_path"] == [None, list(range(8))]
        system.store.set("tracing", True)
        system.backend.entered.clear()
        system.backend.resume.clear()
        try:
            hidden = pool.submit(send, "off")
            assert system.backend.entered.wait(3)
            assert active() == []
        finally:
            system.backend.resume.set()
        assert hidden.result().is_success
        assert len(system.store.rows("traces")) == 2


def test_source_history_is_bounded_and_reconciled():
    m = telemetry.Measurement("/v1/chat/completions")
    for i in range(100):
        m.committed("lookup", list(range(i, i + 8)))
    invalid = [["private"] * 8, [4] * 8, [0], list(range(249, 257)), {}, None]
    for source, row in zip(
        ["history", "hint", "forced", "secret", None, {}], invalid, strict=True
    ):
        m.committed(source, row)
    assert m.snapshot()["committed"] == 106
    assert m.snapshot()["token_path"] == "L" * 58 + "CHF???"
    rows = m.snapshot()["expert_path"]
    assert len(rows) == 64 and rows[0] == tuple(range(42, 50))
    assert rows[-6:] == (None,) * 6
    m.attach(
        {
            "usage": {"completion_tokens": 105},
            "choices": [{"finish_reason": "stop"}],
        }
    )
    assert "token_path" not in m.data
    assert "expert_path" not in m.data


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("messages", []),
        ("messages", [17]),
        ("model", "missing"),
        ("n", 2),
        ("tools", ["read"]),
        ("stream_options", None),
        ("user", {}),
        ("nanoattention_options", []),
    ],
)
def test_bad_requests_are_traced_and_release_permits(system, field, value):
    r = httpx.post(
        system.url + "/chat/completions",
        json={**CHAT, field: value},
        headers=headers(system, **{"X-Nano-Trace": "on"}),
    )
    assert r.status_code == 400, r.text
    assert record(system, r.headers["X-Request-ID"])["status"] == 400
    assert (
        sdk(system).chat.completions.create(**CHAT).choices[0].message.content
        == "42"
    )


def test_origin_host_and_body_limits(system):
    for h in (
        {"Host": "foreign.invalid"},
        {"Origin": "https://foreign.invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        assert (
            httpx.get(
                system.url + "/models", headers=headers(system, **h)
            ).status_code
            == 403
        )
    c = http.client.HTTPConnection(
        "127.0.0.1", system.api.server_port, timeout=3
    )
    c.request(
        "POST",
        "/v1/chat/completions",
        headers=headers(
            system,
            **{
                "Content-Type": "application/json",
                "Content-Length": str(9 * 1024 * 1024),
            },
        ),
    )
    assert c.getresponse().status == 413
    c.close()
    assert (
        httpx.post(
            system.url + "/responses",
            content="{",
            headers=headers(system, **{"Content-Type": "application/json"}),
        ).status_code
        == 400
    )
    assert (
        httpx.post(
            system.url + "/responses", content="{}", headers=headers(system)
        ).status_code
        == 415
    )


def test_sdk_chat_tools_stream_and_trace(system):
    client = sdk(system)
    call = (
        client.chat.completions.create(**CHAT, tools=[TOOL]).choices[0].message
    )
    assert call.tool_calls[0].function.name == "read_receipt"
    echo = client.chat.completions.create(
        model=MODEL,
        messages=[
            *CHAT["messages"],
            call.model_dump(exclude_none=True),
            {
                "role": "tool",
                "tool_call_id": "call_fixture",
                "content": "sample-receipt",
            },
        ],
        tools=[TOOL],
    )
    assert echo.choices[0].message.content == "sample-receipt"
    raw = client.chat.completions.with_raw_response.create(
        **CHAT,
        stream=True,
        stream_options={"include_usage": True},
        extra_headers={"X-Nano-Trace": "on"},
    )
    parts = list(raw.parse())
    assert (
        "".join(c.choices[0].delta.content or "" for c in parts if c.choices)
        == "42"
    )
    assert parts[-1].usage.total_tokens == 14
    t = record(system, raw.headers["x-request-id"])
    assert t["first_event_ms"] <= t["delivery_ms"] <= t["total_ms"]
    assert t["decode_tps"] == 20
    for forbidden in (
        "Give a number",
        "unexpected_secret",
        system.key,
        "sample-receipt",
    ):
        assert forbidden not in json.dumps(t)


def test_sdk_responses_text_tools_and_stream(system):
    client = sdk(system)
    assert (
        client.responses.create(
            model=MODEL, input="Give a number.", store=False
        ).output_text
        == "42"
    )
    tool = {"type": "function", **TOOL["function"]}
    r = client.responses.create(
        model=MODEL, input="Get the receipt.", tools=[tool]
    )
    call = r.output[0]
    assert r.tools[0].name == tool["name"]
    assert call.type == "function_call"
    with client.responses.stream(
        model=MODEL,
        input=[
            {"role": "user", "content": "Get the receipt."},
            call.model_dump(exclude_none=True),
            {
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": "example-123",
            },
        ],
        tools=[tool],
    ) as stream:
        events = list(stream)
        assert stream.get_final_response().output_text == "example-123"
        assert events[-1].type == "response.completed"
    for field in (
        {"store": True},
        {"previous_response_id": "missing"},
        {"text": {"format": "wrong"}},
        {"input": [{"type": "unknown"}]},
    ):
        assert (
            httpx.post(
                system.url + "/responses",
                json={"model": MODEL, "input": "x", **field},
                headers=headers(system),
            ).status_code
            == 400
        )


def test_tracing_switch_and_redaction(system):
    base = system.url[:-3] + "/nano"
    h = headers(system)
    assert httpx.put(
        base + "/tracing", headers=h, json={"enabled": True}
    ).is_success
    for cap, wanted in ((None, "on"), ("off", "off")):
        r = httpx.get(
            system.url + "/models",
            headers={**h, **({"X-Nano-Trace": cap} if cap else {})},
        )
        assert r.headers["X-Nano-Trace"] == wanted
        if cap is None:
            assert re.fullmatch("req_[0-9a-f]{32}", r.headers["x-request-id"])
            record(system, r.headers["x-request-id"])
    assert len(httpx.get(base + "/traces", headers=h).json()["items"]) == 1
    assert httpx.delete(base + "/traces", headers=h).is_success
    assert system.store.rows("traces") == []


def test_contention_and_worker_failure(system):
    system.backend.resume.clear()
    url = system.url + "/chat/completions"
    h = headers(system, **{"X-Nano-Trace": "on"})
    with concurrent.futures.ThreadPoolExecutor() as pool:
        first = pool.submit(httpx.post, url, json=CHAT, headers=h, timeout=8)
        assert system.backend.entered.wait(3)
        full = httpx.post(url, json=CHAT, headers=h)
        system.backend.resume.set()
        assert first.result().is_success
    assert full.status_code == 429 and full.headers["Retry-After"] == "1"
    r = httpx.post(
        url,
        json={
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Simulate backend failure"}
            ],
        },
        headers=h,
    )
    assert r.status_code == 502 and "sensitive diagnostic" not in r.text
    assert record(system, r.headers["x-request-id"])["status"] == 502
    assert httpx.post(url, json=CHAT, headers=h).is_success


def test_named_diagnostics_and_legacy_trace_headers(system):
    base = system.url.removesuffix("/v1")
    for prefix in ("evoninfer", "nano"):
        address = f"{base}/{prefix}/diagnostics"
        assert httpx.get(address).status_code == 401
        assert httpx.get(address, headers=headers(system)).status_code == 200
    response = httpx.post(
        system.url + "/chat/completions",
        json=CHAT,
        headers=headers(system, **{"X-Evoninfer-Trace": "on"}),
    )
    assert response.status_code == 200
    assert (
        response.headers["X-Evoninfer-Trace"]
        == response.headers["X-Nano-Trace"]
        == "on"
    )
    record = httpx.get(
        base + "/evoninfer/traces/" + response.headers["X-Request-ID"],
        headers=headers(system),
    )
    assert record.status_code == 200
    conflict = httpx.get(
        system.url + "/models",
        headers=headers(
            system, **{"X-Evoninfer-Trace": "off", "X-Nano-Trace": "on"}
        ),
    )
    assert conflict.status_code == 400


@pytest.mark.parametrize("route", ["chat/completions", "responses"])
def test_prompt_cache_routing_and_validation_before_admission(
    system, monkeypatch, route
):
    received = []

    def prepare(body):
        received.append(body.get("prompt_cache_key"))
        return body

    monkeypatch.setattr(system.backend, "prepare", prepare)
    body = (
        CHAT if route == "chat/completions" else dict(model=MODEL, input="Test")
    )
    with httpx.Client(headers=headers(system)) as client:
        for key in ("", "  ", 1, [], "a" * 257, "private-project"):
            response = client.post(
                system.url + "/" + route, json=dict(body, prompt_cache_key=key)
            )
            assert response.status_code == (
                200 if key == "private-project" else 400
            )
    assert received == ["private-project"]
