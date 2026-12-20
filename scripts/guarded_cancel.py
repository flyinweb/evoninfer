"""AX-02/08. Reset a queued TCP connection beside a retained, scoped prefix."""

import http.client
import json
import os
import select
import socket
import struct
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import guarded_pressure as pressure
import guarded_reader_exit as previous
import guarded_recovery as recovery
import measure_guarded_mma as guarded
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import api, config, hardware, memory, peer, telemetry
from evoninfer.engine import gguf

HEADER = "X-AX-Queue-Probe"


def cases():
    """Counterbalance the two policies with identical operands and opposite scopes."""
    for j, route in enumerate(("/v1/chat/completions", "/v1/responses")):
        for stream in (False, True):
            first = bool(j ^ stream)
            for candidate in (first, not first):
                yield route, stream, candidate


def fixture(index, phase):
    """A controls the active and follow-up turns. Only the abandoned turn uses B."""
    route, stream, _ = list(cases())[index]
    case = (
        route,
        (stream if phase == "reset" else phase == "follow"),
        ("agent" if "chat" in route else "code"),
        "recover",
    )
    turn = (index // 2) * 3 + ("owner", "reset", "follow").index(phase)
    body, expected = recovery.request(420 + turn, *case)
    body["prompt_cache_key"] = (
        "abandoned-" if phase == "reset" else "active-"
    ) + str(index)
    return case, body, expected


def worker():
    """Observe admission in a disposable server. No request body or key is logged."""
    folder = Path(os.environ["AX_CANCEL_PROBE"])
    local = threading.local()
    sockets = {}
    original = api.ApiHandler._completion
    mark = api.Usage.mark
    prepare = gguf.GgufBackend.prepare_scoped
    execute = telemetry.Measurement.execute
    finish = telemetry.Measurement.finish

    def completion(handler, route, m, headers):
        label = handler.headers.get(HEADER)
        if label:
            index, phase = label.split("-")
            local.trace = dict(label=label, phase=phase, prepared=0, executed=0)
            local.index = int(index)
            local.backend = handler.server.backend
            m.probe = local.trace
            if phase == "reset":
                sockets[index] = handler.connection
        return original(handler, route, m, headers)

    def transition(usage, connection, key_id=None, phase="connected"):
        mark(usage, connection, key_id, phase)
        if phase == "generating" and hasattr(local, "trace"):
            trace = local.trace
            if list(cases())[local.index][2]:
                trace["checked"] = True
                peer.check_peer(connection)

    def observed(backend, payload, application_id):
        if hasattr(local, "trace"):
            local.trace["prepared"] += 1
        return prepare(backend, payload, application_id)

    def measured(m, backend, plan):
        if not hasattr(m, "probe"):
            return execute(m, backend, plan)
        trace = m.probe
        trace["executed"] += 1
        trace["same_scope"] = (
            plan[2] is not None and backend.native.prefix_scope == plan[2]
        )
        answer = execute(m, backend, plan)
        trace["cache_requested"] = plan[0]["cache_prompt"]
        trace["cached_tokens"] = (
            answer["usage"]
            .get("prompt_tokens_details", {})
            .get("cached_tokens")
        )
        if trace["phase"] == "owner":
            index = str(local.index)
            gate = backend.gate
            (folder / (index + ".held")).touch()
            pressure.wait(
                lambda: gate.outstanding() == 2, "Missing queued peer"
            )
            trace["pending"] = gate.outstanding()
            (folder / (index + ".queued")).touch()
            pressure.wait(
                (folder / (index + ".reset")).exists, "Missing TCP reset"
            )
            conn = sockets.pop(index)
            require(
                select.select([conn], [], [], 5)[0], "Peer reset not visible"
            )
            trace["ready"] = True
        return answer

    def done(m, store, status, runtime_id=None):
        finish(m, store, status, runtime_id)
        if hasattr(m, "probe"):
            trace = m.probe
            trace.update(
                status=status,
                error=m.data.get("error"),
                outstanding=local.backend.gate.outstanding(),
            )
            save(folder / (trace["label"] + ".json"), trace)

    with (
        patch.object(api.ApiHandler, "_completion", completion),
        patch.object(api.Usage, "mark", transition),
        patch.object(gguf.GgufBackend, "prepare_scoped", observed),
        patch.object(telemetry.Measurement, "execute", measured),
        patch.object(telemetry.Measurement, "finish", done),
    ):
        return guarded.worker()


def run(path):
    """Compare six normal, half-closed and reset clients per matched pair."""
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
        patch.dict(os.environ, SCREEN_MAC16="iq1-compact", AX_CANCEL_PROBE=tmp),
        guarded.warm.study.screen_mac16.server(
            __file__, 16, False, data, expected_draft=False
        ) as client,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        folder = Path(tmp)
        data["initial"] = previous.inspect(client, data)
        data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)

        def send(i, phase):
            case, body, _ = fixture(i, phase)
            label = f"{i}-{phase}"
            conn = http.client.HTTPConnection(
                "127.0.0.1", client.base_url.port, timeout=120
            )
            try:
                conn.request(
                    "POST",
                    case[0],
                    json.dumps(body).encode(),
                    {
                        "Content-Type": "application/json",
                        "Authorization": client.headers["Authorization"],
                        HEADER: label,
                        "Connection": "close",
                    },
                )
                item = dict(input_sha256=fingerprint(body))
                if phase == "reset":
                    pressure.wait((folder / f"{i}.queued").exists, "Not queued")
                    conn.sock.setsockopt(
                        socket.SOL_SOCKET,
                        socket.SO_LINGER,
                        struct.pack("ii", 1, 0),
                    )
                    conn.close()
                    (folder / f"{i}.reset").touch()
                else:
                    if phase == "follow":
                        conn.sock.shutdown(socket.SHUT_WR)
                    with conn.getresponse() as response:
                        item.update(
                            status=response.status,
                            wire=response.read().decode(),
                        )
                log = folder / (label + ".json")
                pressure.wait(log.exists, "Missing final accounting", 120)
                item["trace"] = json.loads(log.read_text())
                return item
            finally:
                conn.close()

        try:
            for i, case in enumerate(cases()):
                row = dict(case=case)
                data["rows"].append(row)
                owner = pool.submit(send, i, "owner")
                pressure.wait(
                    (folder / f"{i}.held").exists, "No active owner", 120
                )
                row["reset"] = send(i, "reset")
                row["owner"] = owner.result(timeout=120)
                row["follow"] = send(i, "follow")
                row["after"] = previous.inspect(client, data)
                save(path, data)
                print(
                    i,
                    case,
                    row["reset"]["trace"],
                    row["follow"]["trace"],
                    flush=True,
                )
        finally:
            save(path, data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    run(Path(sys.argv[1]))
