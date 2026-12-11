"""Admission, transport and clock contracts for the isolated Metal service study."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiments.private_http_queues import (  # noqa: E402
    Admission,
    LaneSession,
    Owner,
    OwnerWarmBackend,
)
from measure_m2_http_queues import overlap  # noqa: E402

from evoninfer.engine.backend import LocalBackend  # noqa: E402


def payload(name):
    return {"user": name, "messages": [{"role": "user", "content": name}]}


def test_same_owner_waits_while_another_owner_can_run():
    gate = Admission(
        [SimpleNamespace(awaiting_tools=set()) for _ in range(2)], capacity=3
    )
    assert gate.acquire_for(payload("first"))
    original = gate.local.lane
    waiting = threading.Event()

    def enter(name):
        if name == "first":
            waiting.set()
        assert gate.acquire_for(payload(name))
        lane = gate.local.lane
        gate.release()
        return lane

    with ThreadPoolExecutor(max_workers=2) as executor:
        blocked = executor.submit(enter, "first")
        assert waiting.wait(2)
        other = executor.submit(enter, "second")
        assert other.result(timeout=2) != original
        assert not blocked.done()
        assert not gate.pause_if_idle()
        gate.release()
        assert blocked.result(timeout=2) == original
    assert gate.pause_if_idle()
    assert not gate.acquire_for(payload("third"))
    gate.resume()
    assert gate.acquire_for(payload("third"))
    gate.release()
    assert gate.wait_idle(1)


def test_native_channels_share_a_child_but_do_not_mix_streams():
    child = """
import json, os, socket, threading
def serve(index, fd):
    with socket.socket(fileno=int(fd)) as sock, sock.makefile("rwb") as stream:
        for line in stream:
            value = json.loads(line)
            token = value["tokens"][0]
            for response in ({"id":value["id"], "delta":token},
                             {"id":value["id"], "http_queue_lane":index, "tokens":[token]}):
                stream.write(json.dumps(response).encode() + b"\\n")
            stream.flush()
threads = [threading.Thread(target=serve, args=(i, fd)) for i, fd
           in enumerate(os.environ["EVON_M2_HTTP_FDS"].split(","))]
for thread in threads: thread.start()
for thread in threads: thread.join()
"""
    owner = Owner()

    def turn(i):
        with LaneSession(
            owner, i, [sys.executable, "-c", child], timeout=5
        ) as session:
            emitted = []
            result = session.request(
                {"id": 7, "tokens": [101 + i], "max_tokens": 1},
                on_token=emitted.append,
            )
            return session.process.pid, result["tokens"], emitted

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(turn, range(4)))
        proc = owner.process
        assert owner.starts == 1 and {r[0] for r in results} == {proc.pid}
        assert all(
            tokens == emitted == [101 + i]
            for i, (_, tokens, emitted) in enumerate(results)
        )
    finally:
        owner.close(True)
    assert proc.returncode == 0 and owner.process is None


def test_owner_warmup_retries_failed_initialization_and_restarts(monkeypatch):
    owner = Owner()
    owner.process = object()
    calls = []

    def warm(self):
        calls.append(self)
        if len(calls) == 1:
            raise RuntimeError("Initialization failed")
        self.worker.pool.memory["supports_prefix_boundary"] = True

    monkeypatch.setattr(LocalBackend, "_warm", warm)
    views = []
    for _ in range(4):
        instance = object.__new__(OwnerWarmBackend)
        instance.worker = SimpleNamespace(
            transport=SimpleNamespace(owner=owner),
            pool=SimpleNamespace(memory={}, warmed_worker=None),
        )
        views.append(instance)
    with pytest.raises(RuntimeError, match="Initialization failed"):
        views[0]._warm()
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda view: view._warm(), views))
    assert len(calls) == 2 and owner.prefix_boundary_supported
    assert sum(bool(v.worker.pool.memory) for v in views) == 1
    assert all(v.worker.transport.prefix_pool is v.worker.pool for v in views)
    owner.process = object()
    views[0]._warm()
    assert len(calls) == 3


def test_native_clock_excludes_touching_intervals_and_rejects_duplicate_lanes():
    def frame(lane, start, end):
        return dict(
            http_queue_lane=lane,
            prefill_forwards=1,
            prefill_started=start,
            decode_started=start,
            decode_seconds=end - start,
        )

    result = overlap([frame(0, 10, 13), frame(1, 11, 12), frame(1, 13, 14)])
    assert result == {"max_simultaneous_lanes": 2, "overlapping_native_s": 1}
    with pytest.raises(ValueError, match="same lane"):
        overlap([frame(0, 10, 13), frame(0, 11, 12)])
