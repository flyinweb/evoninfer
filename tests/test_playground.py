"""Exercise the Playground over authenticated Studio and inference sockets."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from test_studio import login


@pytest.mark.parametrize("route", ["chat/completions", "responses"])
@pytest.mark.parametrize("stream", [False, True])
def test_generate_and_correlate_recording(system, route, stream):
    payload = {"stream": stream}
    if route == "responses":
        payload["input"] = "Return 42."
    else:
        payload["messages"] = [{"role": "user", "content": "Return 42."}]
    with login(system) as client:
        response = client.post(
            "/api/playground/" + route,
            json=payload,
            headers={
                "X-Evoninfer-Trace": "on",
                "X-Evoninfer-Endpoint": system.url,
            },
        )
        assert response.status_code == 200
        assert "42" in response.text
        assert system.key not in response.text and system.key not in str(
            response.headers
        )
        request_id = response.headers["x-request-id"]
        assert response.headers["x-evoninfer-trace"] == "on"
        if stream:
            assert response.headers["content-type"] == "text/event-stream"
            final = (
                "response.completed" if route == "responses" else "data: [DONE]"
            )
            assert final in response.text
        elif route == "responses":
            assert response.json()["output"][0]["content"][0]["text"] == "42"
        else:
            assert response.json()["choices"][0]["message"]["content"] == "42"
        trace = client.get("/api/traces/" + request_id).json()
        assert trace["id"] == request_id and trace["route"] == "/v1/" + route


def test_trace_lookup_waits_for_the_completed_reply_to_be_recorded(
    system, monkeypatch
):
    writing, release = threading.Event(), threading.Event()
    record = system.store.record

    def delayed_record(table, item):
        if table == "traces":
            writing.set()
            assert release.wait(5)
        record(table, item)

    monkeypatch.setattr(system.store, "record", delayed_record)
    with login(system) as client, ThreadPoolExecutor(max_workers=1) as pool:
        try:
            reply = client.post(
                "/api/playground/responses",
                json={"input": "Return 42."},
                headers={"X-Evoninfer-Trace": "on"},
            )
            reply.raise_for_status()
            assert writing.wait(3)
            request_id = reply.headers["x-request-id"]
            lookup = pool.submit(client.get, "/api/traces/" + request_id)
            with pytest.raises(TimeoutError):
                lookup.result(timeout=0.15)
        finally:
            release.set()
        assert lookup.result(timeout=3).json()["id"] == request_id


def test_generation_boundary_and_wire_errors(system):
    path = "/api/playground/chat/completions"
    payload = {"messages": [{"role": "user", "content": "Go"}]}
    assert (
        httpx.post(
            system.base + path, json=payload, headers={"X-Nano-UI": "1"}
        ).status_code
        == 401
    )
    with login(system) as client:
        assert (
            client.post(
                path,
                json=payload,
                headers={"X-Evoninfer-Endpoint": "https://changed.example/v1"},
            ).status_code
            == 409
        )
        assert (
            client.post("/api/playground/evoninfer/keys", json={}).status_code
            == 404
        )
        assert (
            client.post(
                path, json=payload, headers={"X-Evoninfer-Trace": "invalid"}
            ).status_code
            == 400
        )
        bad = client.post(path, json={"messages": []})
        assert bad.status_code == 400 and bad.json()["error"]["message"]
        quiet = client.post(
            path, json=payload, headers={"X-Evoninfer-Trace": "off"}
        )
        assert quiet.headers["x-evoninfer-trace"] == "off"
        assert system.key not in json.dumps(quiet.json())
        assert "nanoattention" not in quiet.json()
        client.headers.pop("X-Nano-UI")
        assert client.post(path, json=payload).status_code == 403
