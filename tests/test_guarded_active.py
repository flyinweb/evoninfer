"""AX-02/05/08. Validate cancellation while a strict SSE answer is buffered."""

import http.client
import json
import queue
import socket
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evoninfer import stream_wait


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_guarded_active

    return check_guarded_active


@pytest.fixture
def attempt(check):
    return (
        check.ROOT
        / "docs/performance/experiments/mac16-guarded-active/attempts/20261220T031104Z-e3fb4734"
    )


def test_frame_returns_without_polling():
    frames = queue.SimpleQueue()
    frames.put(("done", 42))
    assert stream_wait.wait_for_frame(frames, None) == ("done", 42)


@pytest.mark.parametrize("reset", [True, False])
def test_silent_wait_deadline(monkeypatch, reset):
    ticks = []

    def get(*, timeout):
        ticks.append(timeout)
        raise queue.Empty

    monkeypatch.setattr(
        stream_wait, "time", SimpleNamespace(monotonic=lambda: sum(ticks))
    )
    peer = Mock()
    peer.getsockopt.return_value = int(reset)
    with pytest.raises(ConnectionResetError if reset else queue.Empty):
        stream_wait.wait_for_frame(SimpleNamespace(get=get), peer)
    assert sum(ticks) == pytest.approx(0.1 if reset else 2)
    assert max(ticks) <= 0.1
    assert peer.getsockopt.call_count == len(ticks)


def test_opening_rejects_leaked_text_or_false_completion(check):
    delta = dict(role="assistant")
    frame = dict(choices=[dict(index=0, delta=delta, finish_reason=None)])

    def wire():
        return "data: " + json.dumps(frame) + "\n\n"

    check.opening(wire() + ": processing\n\n", True)
    with pytest.raises(ValueError):
        check.opening(wire() + "data: [DONE]\n\n", True)
    delta["content"] = "partial"
    with pytest.raises(ValueError):
        check.opening(wire(), True)


@pytest.mark.parametrize("index", [0, 2])
def test_live_handler_cancels_before_keepalive(
    system, monkeypatch, check, index
):
    case, body, expected = check.study.fixture(index, "recover")
    backend = system.backend
    original = backend.execute
    backend.resume.clear()

    def answer(payload):
        result = original(payload)
        result["choices"][0]["message"]["content"] = json.dumps(expected)
        return result

    monkeypatch.setattr(backend, "execute", answer)

    def send():
        conn = http.client.HTTPConnection(
            "127.0.0.1", system.api.server_port, timeout=5
        )
        conn.request(
            "POST",
            case[0],
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + system.key,
                "X-Evoninfer-Trace": "on",
            },
        )
        return conn

    conn = send()
    try:
        assert backend.entered.wait(5)
        conn.sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        conn.close()
        assert backend.resume.wait(1)
    finally:
        conn.close()
        backend.resume.set()
    deadline = time.monotonic() + 5
    while (
        not (rows := system.store.rows("traces"))
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    (trace,) = rows
    assert (trace["status"], trace["error"]) == (499, "client_disconnected")
    conn = send()
    try:
        conn.sock.shutdown(socket.SHUT_WR)
        with conn.getresponse() as response:
            check.recovery.grade(
                dict(status=response.status, wire=response.read().decode()),
                case,
                expected,
            )
    finally:
        conn.close()


def test_recorded_active_cancellation(check, attempt):
    report = check.audit(attempt)
    assert report == check.load(attempt.parents[1] / "audit.json")
    assert report["screen_pass"] and not report["product_qualified"]
    for arm in ("control", "candidate"):
        assert report[arm]["exact"] == 6 and report[arm]["reused"] == [192, 192]
    with pytest.raises(ValueError, match="new plan"):
        check.read_plan(attempt.parents[1], execution=True)


@pytest.mark.parametrize(
    "field",
    [
        "finish",
        "write",
        "permit",
        "receipt",
        "opening",
        "delay",
        "scope",
        "recovery",
        "usage",
        "duplicate",
        "digest",
    ],
)
def test_reject_leaks_or_false_recovery(check, attempt, field):
    data = check.load(attempt / "cases.json")
    row = data["rows"][2]
    cancel = row["cancel"]
    t = cancel["trace"]
    if field == "finish":
        t["finish"] = "stop"
    elif field == "write":
        t["writes_after"] += 1
    elif field == "permit":
        t["outstanding"] = 1
    elif field == "receipt":
        row["reuse"]["wire"] = row["recover"]["wire"]
    elif field == "opening":
        cancel["wire"] = cancel["wire"].replace(
            '"output": []', '"output": ["partial"]'
        )
        assert "partial" in cancel["wire"]
    elif field == "delay":
        for key in ("abort_ns", "done_ns", "execution_end_ns"):
            t[key] += 250_000_000
    elif field == "scope":
        row["reuse"]["trace"]["same_scope"] = False
    elif field == "recovery":
        row["recover"]["trace"]["cached_tokens"] = 192
    elif field == "usage":
        t["cached_tokens"] = 0
    elif field == "duplicate":
        t["aborts"] = 2
    else:
        cancel["input_sha256"] = "0" * 64
    try:
        report = check.grade(data)
    except ValueError:
        return
    assert not report["screen_pass"]
