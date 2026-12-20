"""AX-02/05/08. Reset a real TCP client after native strict output begins."""

import http.client
import json
import os
import queue
import select
import socket
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import guarded_pressure as pressure
import guarded_reader_exit as previous
import guarded_recovery as recovery
import measure_guarded_mma as guarded
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import api, config, hardware, memory, stream_wait, telemetry
from evoninfer.engine import gguf

HEADER = "X-AX-Active-Probe"
PHASES = ("prime", "cancel", "recover", "reuse")


def cases():
    """Reverse arm order on the second route to avoid a fixed launch order."""
    for route, kind, first in (
        ("/v1/chat/completions", "agent", False),
        ("/v1/responses", "code", True),
    ):
        for fast in (first, not first):
            yield route, kind, fast


def fixture(index, phase):
    """Use a genuine long nested receipt during the fault and fresh intact replies."""
    route, kind, _ = list(cases())[index]
    case = (route, True, kind, "recover")
    body, expected = recovery.request(
        540 + index // 2 * 10 + PHASES.index(phase), *case
    )
    body["prompt_cache_key"] = f"active-probe-{index}"
    if phase == "cancel":
        # Long enough to keep the decoder busy beyond one public heartbeat.
        chat = kind == "agent"
        record = body["messages" if chat else "input"][-1]
        field = "content" if chat else "output"
        observation = json.loads(record[field])
        observation["current"]["changes"].extend(
            dict(label=f"probe-{n}", count=n, applied=n % 2 == 0)
            for n in range(32)
        )
        record[field] = json.dumps(observation)
        body["max_tokens" if chat else "max_output_tokens"] = 2048
        expected = None
    return case, body, expected


def worker():
    """Observe native frames without pausing the reader or injecting an exception."""
    folder = Path(os.environ["AX_ACTIVE_PROBE"])
    local = threading.local()
    completion = api.ApiHandler._completion
    execute = telemetry.Measurement.execute
    finish = telemetry.Measurement.finish
    abort = gguf.GgufBackend.abort
    collect = gguf.collect

    def observe(handler, route, m, headers):
        label = handler.headers.get(HEADER)
        if label:
            index, phase = label.split("-")
            local.fast = list(cases())[int(index)][2]
            local.connection = handler.connection
            local.backend = handler.server.backend
            local.trace = m.probe = dict(
                label=label,
                phase=phase,
                fast=local.fast,
                executed=0,
                aborts=0,
                content_frames=0,
            )
        return completion(handler, route, m, headers)

    class Frames:
        """Select a wait policy only on this disposable API's SSE result queue."""

        def __init__(self):
            self.q = queue.SimpleQueue()
            self.put = self.q.put

        def get(self, *, timeout):
            if getattr(local, "fast", False):
                return stream_wait.wait_for_frame(
                    self.q, local.connection, timeout=timeout
                )
            return self.q.get(timeout=timeout)

    def chunks(response, trace):
        for line in response:
            yield line
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            choices = json.loads(line[5:]).get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                trace["content_frames"] += 1
                if trace["content_frames"] == 1:
                    trace["first_ns"] = time.monotonic_ns()
                    (folder / (trace["label"] + ".first")).touch()

    def collector(response, emit, **options):
        m = telemetry.ACTIVE.get()
        if hasattr(m, "probe"):
            require(
                emit is None and options.get("constrained"),
                "Expected strict buffered generation",
            )
            response = chunks(response, m.probe)
        return collect(response, emit, **options)

    def measured(m, backend, plan):
        if not hasattr(m, "probe"):
            return execute(m, backend, plan)
        trace = m.probe
        trace["executed"] += 1
        trace["same_scope"] = (
            plan[2] is not None and backend.native.prefix_scope == plan[2]
        )
        trace["writes_before"] = backend.prefix_stats["writes"]
        try:
            answer = execute(m, backend, plan)
            trace["cached_tokens"] = (
                answer["usage"]
                .get("prompt_tokens_details", {})
                .get("cached_tokens")
            )
            return answer
        finally:
            trace["execution_end_ns"] = time.monotonic_ns()

    def interrupted(backend):
        if hasattr(local, "trace"):
            trace = local.trace
            trace["aborts"] += 1
            trace["abort_ns"] = time.monotonic_ns()
            trace["active_at_abort"] = backend.active
            trace["live_at_abort"] = bool(
                backend.native and backend.native.process.poll() is None
            )
        return abort(backend)

    def done(m, store, status, runtime_id=None):
        finish(m, store, status, runtime_id)
        if hasattr(m, "probe"):
            trace = m.probe
            backend = local.backend
            trace.update(
                done_ns=time.monotonic_ns(),
                status=status,
                error=m.data.get("error"),
                finish=m.data.get("finish"),
                active=backend.active,
                outstanding=backend.gate.outstanding(),
                writes_after=backend.prefix_stats["writes"],
            )
            save(folder / (trace["label"] + ".json"), trace)

    with (
        patch.object(api.ApiHandler, "_completion", observe),
        patch.object(
            api, "queue", SimpleNamespace(SimpleQueue=Frames, Empty=queue.Empty)
        ),
        patch.object(telemetry.Measurement, "execute", measured),
        patch.object(telemetry.Measurement, "finish", done),
        patch.object(gguf, "collect", collector),
        patch.object(gguf.GgufBackend, "abort", interrupted),
    ):
        return guarded.worker()


def reset(client, route, body, label, folder, item):
    """Read the live opening and reset only this test socket after native content."""
    conn = http.client.HTTPConnection(
        "127.0.0.1", client.base_url.port, timeout=60
    )
    try:
        conn.request(
            "POST",
            route,
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": client.headers["Authorization"],
                HEADER: label,
                "X-Evoninfer-Trace": "on",
                "Connection": "close",
            },
        )
        sock = conn.sock
        raw = bytearray()
        marker = folder / (label + ".first")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if select.select([sock], [], [], 0.01)[0]:
                chunk = sock.recv(65536)
                require(
                    chunk and len(raw) < 1 << 20,
                    "Premature close or oversized wire",
                )
                raw.extend(chunk)
            elif (
                marker.exists() and b"\r\n\r\n" in raw and raw.endswith(b"\n\n")
            ):
                break
        else:
            raise TimeoutError("No active native output and public opening")
        headers, wire = raw.split(b"\r\n\r\n", 1)
        item.update(status=int(headers.split()[1]), wire=wire.decode())
        sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        item["reset_ns"] = time.monotonic_ns()
    finally:
        conn.close()


def run(path):
    """Recover on the same API. Record only synthetic histories and redacted diagnostics."""
    host = hardware.identity()
    require(
        not path.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and memory.pressure() == 1,
        "Host mismatch",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        rows=[],
        scheduler=sha(config.native_library()),
    )
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(os.environ, SCREEN_MAC16="iq1-compact", AX_ACTIVE_PROBE=tmp),
        guarded.warm.study.screen_mac16.server(
            __file__, 16, False, data, expected_draft=False
        ) as client,
    ):
        folder = Path(tmp)
        data["initial"] = previous.inspect(client, data)
        data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
        try:
            for i, case in enumerate(cases()):
                row = dict(case=case)
                data["rows"].append(row)
                for phase in PHASES:
                    _, body, _ = fixture(i, phase)
                    item = row[phase] = dict(input_sha256=fingerprint(body))
                    label = f"{i}-{phase}"
                    if phase == "cancel":
                        reset(client, case[0], body, label, folder, item)
                    else:
                        response = client.post(
                            case[0],
                            json=body,
                            headers={HEADER: label, "X-Evoninfer-Trace": "on"},
                            timeout=120,
                        )
                        item.update(
                            status=response.status_code,
                            wire=response.content.decode(),
                        )
                    log = folder / (label + ".json")
                    pressure.wait(log.exists, "Missing request accounting", 60)
                    item["trace"] = json.loads(log.read_text())
                    item["after"] = previous.inspect(client, data)
                    if phase == "recover":
                        item["metal_sha256"] = guarded.warm.verify(
                            guarded.FOLDER, 2048
                        )
                    save(path, data)
                    print(
                        label,
                        item["trace"]["status"],
                        item["trace"]["content_frames"],
                        item["after"]["starts"],
                        flush=True,
                    )
        finally:
            save(path, data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    run(Path(sys.argv[1]))
