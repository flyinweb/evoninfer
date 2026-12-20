"""AX-02/08. Detect reset clients without consuming data or rejecting TCP FIN."""

import http.client
import json
import socket
import struct
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from select import select

import pytest

from evoninfer import config
from evoninfer.peer import check_peer


@contextmanager
def loopback():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(5)
        with socket.create_connection(
            listener.getsockname(), timeout=5
        ) as client:
            server, _ = listener.accept()
            with server:
                server.settimeout(5)
                yield client, server


def test_pending_reset_precedes_inference():
    with loopback() as (client, server):
        client.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        client.close()
        assert select([server], [], [], 5)[0]
        with pytest.raises(ConnectionResetError):
            check_peer(server)


def test_preserve_bytes_and_half_close():
    with loopback() as (client, server):
        check_peer(server)
        client.sendall(b"test")
        client.shutdown(socket.SHUT_WR)
        assert select([server], [], [], 5)[0]
        check_peer(server)
        assert server.recv(4, socket.MSG_WAITALL) == b"test"
        assert server.recv(1) == b""
        check_peer(server)
        server.sendall(b"ok")
        assert client.recv(2, socket.MSG_WAITALL) == b"ok"


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_guarded_cancel

    return check_guarded_cancel


@pytest.fixture
def attempt(check):
    return (
        check.ROOT
        / "docs/performance/experiments/mac16-guarded-cancel/attempts/20261220T023926Z-111aa7b8"
    )


def test_pairs_keep_the_same_operands_without_cross_arm_warming(check):
    for i in range(0, 8, 2):
        for phase in ("owner", "reset", "follow"):
            left, one, a = check.study.fixture(i, phase)
            right, two, b = check.study.fixture(i + 1, phase)
            assert one.pop("prompt_cache_key") != two.pop("prompt_cache_key")
            assert (left, one, a) == (right, two, b)
        keys = [
            check.study.fixture(i, p)[1]["prompt_cache_key"]
            for p in ("owner", "reset", "follow")
        ]
        assert keys[0] == keys[2] != keys[1]


def test_recorded_cancellation(check, attempt):
    report = check.audit(attempt)
    assert report == check.load(attempt.parents[1] / "audit.json")
    assert report["screen_pass"] and not report["product_qualified"]
    assert report["candidate"]["follow_cached_tokens"] == [192] * 4
    assert report["control"]["executed"] == 2


@pytest.mark.parametrize(
    "change", ["status", "permit", "queue", "scope", "wire", "duplicate", "key"]
)
def test_mutations_never_qualify(check, attempt, change):
    data = check.load(attempt / "cases.json")
    row = data["rows"][1]
    if change == "status":
        row["reset"]["trace"]["status"] = 200
    elif change == "permit":
        row["follow"]["trace"]["outstanding"] = 1
    elif change == "queue":
        row["owner"]["trace"]["pending"] = 1
    elif change == "scope":
        row["follow"]["trace"]["same_scope"] = False
    elif change == "wire":
        row["follow"]["wire"] = data["rows"][5]["follow"]["wire"]
    elif change == "duplicate":
        row["reset"]["trace"]["prepared"] = 2
    else:
        row["owner"]["input_sha256"] = row["reset"]["input_sha256"]
    try:
        report = check.grade(data)
    except (ValueError, KeyError):
        return
    assert not report["screen_pass"]


@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("stream", [False, True])
def test_live_handler_releases_reset_before_prepare(
    system, monkeypatch, route, stream
):
    gate = system.backend.gate
    entered = threading.Event()
    resume = threading.Event()
    prepared = []
    original = system.backend.prepare

    def acquire(_):
        entered.set()
        assert resume.wait(5)
        return gate.acquire(timeout=5)

    def prepare(payload):
        prepared.append(True)
        return original(payload)

    monkeypatch.setattr(gate, "acquire_for", acquire, raising=False)
    monkeypatch.setattr(system.backend, "prepare", prepare)

    def send():
        conn = http.client.HTTPConnection(
            "127.0.0.1", system.api.server_port, timeout=5
        )
        body = dict(model=config.MODEL, stream=stream)
        if route.endswith("responses"):
            body["input"] = "Hello"
        else:
            body["messages"] = [dict(role="user", content="Hello")]
        conn.request(
            "POST",
            route,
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
        assert entered.wait(5)
        with system.api.usage.lock:
            (server,) = list(system.api.usage.connections)
        conn.sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        conn.close()
        assert select([server], [], [], 5)[0]
    finally:
        conn.close()
        resume.set()
    deadline = time.monotonic() + 5
    while (
        not (rows := system.store.rows("traces"))
        and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    (trace,) = rows
    assert (trace["status"], trace["error"]) == (499, "client_disconnected")
    assert not prepared and not system.backend.entered.is_set()
    conn = send()
    try:
        conn.sock.shutdown(socket.SHUT_WR)
        with conn.getresponse() as response:
            assert response.status == 200 and b"42" in response.read()
    finally:
        conn.close()
    assert prepared == [True] and system.backend.entered.is_set()


def test_replay_source_never_used_to_fingerprint_a_new_run(check, attempt):
    plan = check.read_plan(attempt.parents[1])
    path = check.ROOT / plan["inputs"]["api.py"]
    receipt = check.load(attempt / "receipt.json")
    assert path.name == "api.py.txt"
    assert check.sha(path) == receipt["inputs_sha256"]["api.py"]
    with pytest.raises(ValueError, match="new plan"):
        check.read_plan(attempt.parents[1], execution=True)
