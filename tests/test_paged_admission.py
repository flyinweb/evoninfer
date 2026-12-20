"""AX-09. Exercise the actual serial gate with synthetic macOS accounting."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from evoninfer import config, memory, paged_model
from evoninfer.engine import gguf, providers
from evoninfer.engine.admission import FusedGate
from evoninfer.engine.gguf import GgufBackend
from evoninfer.http import RequestError

GIB = 1 << 30
CACHE = 64 << 20


@pytest.fixture
def reader(monkeypatch):
    """Use the paged provider without a model, a child process or a timer tick."""
    state = SimpleNamespace(
        host=(GIB, GIB), worker=(GIB, 10 * GIB), pressure=1, alive=True
    )
    process = SimpleNamespace(pid=-7, poll=lambda: None if state.alive else 1)
    state.transport = SimpleNamespace(process=process)
    backend = object.__new__(GgufBackend)
    vars(backend).update(
        native=None,
        memory={},
        include_resident=True,
        prefix_requested=False,
        compact=True,
        join_tail=True,
        store=None,
    )

    def usage(pid):
        if pid == os.getpid():
            return state.host
        return state.worker if pid == process.pid else (None, None)

    monkeypatch.setattr(memory, "usage_bytes", usage)
    monkeypatch.setattr(memory, "pressure", lambda: state.pressure)
    monkeypatch.setattr(gguf, "GgufBackend", lambda *args, **kwargs: backend)
    model = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=9 * GIB))
    monkeypatch.setattr(paged_model, "files", lambda *_: (model, None))
    monkeypatch.setattr(
        paged_model,
        "reader",
        lambda *_args, **_kwargs: paged_model.Reader(
            paged_model.VARIANT,
            True,
            64,
            2048,
            physical_bytes=16 * GIB,
            prefill=paged_model.COLD_MODE,
        ),
    )
    args = SimpleNamespace(
        qwen4_m2max_bundle=None, agent_profile="default", gguf="unused"
    )
    providers._build_paged(
        args,
        dict(metal_limit_mib=0, idle_seconds=0),
        dict(ram_bytes=16 * GIB),
        12 * GIB,
    )
    backend.guard.close()
    return backend, state


def check(guard):
    try:
        guard.check()
    except RequestError as exc:
        assert exc.status == 503
        return exc.code
    return "admitted"


@pytest.mark.parametrize("exited", [False, True])
def test_cold_includes_host_residency_and_row_cache_once(reader, exited):
    backend, state = reader
    if exited:
        backend.native = state.transport
        state.alive = False
    state.host = (GIB, 3 * GIB - CACHE)
    assert check(backend.guard) == "admitted"
    state.host = (GIB, 3 * GIB - CACHE + 1)
    assert check(backend.guard) == "memory_budget"
    assert not backend.guard.blocked


def test_next_request_checks_peak_components_before_timer(reader):
    backend, state = reader
    backend.native = state.transport
    state.worker = (GIB, 11 * GIB)
    assert check(backend.guard) == "admitted"
    state.worker = (GIB, 11 * GIB + 1)
    assert check(backend.guard) == "memory_budget"
    state.worker = (GIB, 10 * GIB)
    backend.memory["metal_allocated_bytes"] = 11 * GIB + 1
    assert check(backend.guard) == "memory_budget"
    backend.memory.clear()
    assert check(backend.guard) == "admitted"
    assert backend.guard.snapshot()["peak_bytes"] == 12 * GIB + 1


@pytest.mark.parametrize(
    "level,expected", [(1, "memory_budget"), (4, "memory_pressure")]
)
def test_queued_tool_rechecks_after_preceding_cold_start(
    reader, level, expected
):
    backend, state = reader
    gate = FusedGate(1)
    assert gate.acquire()
    started = threading.Event()

    def followup():
        started.set()
        assert gate.acquire_for({"messages": [{"role": "tool"}]})
        try:
            return check(backend.guard)
        finally:
            gate.release()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(followup)
        try:
            assert check(backend.guard) == "admitted"
            assert started.wait(2)
            deadline = time.monotonic() + 2
            while gate.outstanding() != 2 and time.monotonic() < deadline:
                time.sleep(0.002)
            assert gate.outstanding() == 2
            assert not future.done()
            backend.native = state.transport
            state.worker = (GIB, 11 * GIB + 1)
            state.pressure = level
        finally:
            gate.release()
        assert future.result(timeout=3) == expected
    assert gate.outstanding() == 0
    state.pressure = 1
    state.worker = (GIB, 10 * GIB)
    assert check(backend.guard) == "admitted"


@pytest.mark.parametrize(
    "expected", ["memory_pressure", "memory_budget", "memory_unavailable"]
)
def test_pressure_during_worker_start_stops_before_prompt(
    monkeypatch, reader, expected
):
    backend, state = reader
    monkeypatch.setattr(memory, "sys", SimpleNamespace(platform="darwin"))
    assert check(backend.guard) == "admitted"

    def launch():
        backend.native = state.transport
        backend.worker_starts += 1
        if expected == "memory_pressure":
            state.pressure = 4
        elif expected == "memory_budget":
            state.worker = (GIB, 11 * GIB + 1)
        else:
            state.worker = (None, None)
        return state.transport

    backend.worker_starts = 0
    backend.worker = launch
    backend.maximum = 4096
    backend.effort = "off"
    monkeypatch.setattr(
        gguf,
        "prompt_length",
        lambda *_: pytest.fail("sent prompt despite pressure"),
    )
    body = dict(
        model=config.MODEL,
        messages=[dict(role="user", content="Hello")],
        max_tokens=32,
    )
    with pytest.raises(RequestError) as err:
        backend.prepare_scoped(body, None)
    assert backend.worker_starts == 1
    assert err.value.status == 503
    assert err.value.code == expected


def test_live_reader_missing_sample_does_not_reuse_old_headroom(
    reader, monkeypatch
):
    backend, state = reader
    monkeypatch.setattr(memory, "sys", SimpleNamespace(platform="darwin"))
    backend.native = state.transport
    assert check(backend.guard) == "admitted"
    state.worker = (None, None)
    assert check(backend.guard) == "memory_unavailable"
    state.worker = (GIB, 10 * GIB)
    assert check(backend.guard) == "admitted"


def test_startup_reservations_are_separate_from_measured_peak(reader):
    backend, state = reader
    guard = backend.guard
    assert check(guard) == "admitted"
    snapshot = guard.snapshot()
    assert snapshot["peak_bytes"] == GIB
    assert snapshot["last_budget_check"] == {
        "phase": "cold",
        "measured_bytes": GIB,
        "startup_bytes": 9 * GIB + CACHE,
    }
    backend.native = state.transport
    assert check(guard) == "admitted"
    assert guard.snapshot()["last_budget_check"] == {
        "phase": "resident",
        "measured_bytes": 11 * GIB,
        "startup_bytes": 0,
    }


def test_missing_watch_sample_clears_total_without_erasing_peak(reader):
    backend, state = reader
    guard = backend.guard
    backend.native = state.transport
    state.worker = (GIB, 11 * GIB + 1)
    assert check(guard) == "memory_budget"
    state.host = (None, None)
    assert guard.sample() is state.transport.process
    snapshot = guard.snapshot()
    assert snapshot["accounted_bytes"] is None
    assert snapshot["peak_bytes"] == 12 * GIB + 1
