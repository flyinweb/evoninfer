"""AX-09/05. Exercise real queued requests under isolated, simulated pressure."""

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import guarded_reader_exit as previous
import guarded_recovery as recovery
import measure_guarded_mma as guarded
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import config, hardware, memory
from evoninfer.engine import gguf
from evoninfer.engine.admission import FusedGate

CAPACITY = 16


def wait(condition, message, seconds=30):
    """Bound the lifetime of every synchronization point in the test child."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise TimeoutError(message)


def fixture(index):
    """Use independent post-tool histories across both API routes."""
    route = ("/v1/chat/completions", "/v1/responses")[index % 2]
    case = (
        route,
        bool(index // 2 % 2),
        "agent" if index % 3 else "code",
        "recover",
    )
    return case, *recovery.request(300 + index, *case)


def worker():
    """Only this disposable API sees synthetic pressure and a larger reservation."""
    folder = Path(os.environ["AX_PRESSURE_PROBE"])
    real_pressure = memory.pressure
    check = memory.MemoryGuard.check
    execute = gguf.GgufBackend.execute
    collect = gguf.collect
    release = FusedGate.release

    def record(event, **fields):
        with (folder / "events").open("a") as log:
            log.write(json.dumps(dict(event=event, **fields)) + "\n")

    def pressure():
        return 4 if (folder / "critical").exists() else real_pressure()

    def admit(guard):
        if (folder / "restart").exists() and guard.backend.native is None:
            gate = guard.backend.gate
            wait(
                lambda: gate.outstanding() == 2,
                "missing concurrent cold request",
            )
            record(
                "cold",
                pending=gate.outstanding(),
                starts=guard.backend.worker_starts,
            )
        if (folder / "reserve").exists():
            require(guard.backend.native is None, "Reader not idle")
            # Fault only the reservation input. No pages allocated or cap changes.
            with patch.object(guard, "startup_cache_bytes", guard.limit):
                return check(guard)
        return check(guard)

    def released(gate):
        release(gate)
        if (folder / "active").exists():
            record(
                "release", outstanding=gate.outstanding(), **gate.statistics()
            )

    def probe(backend, plan):
        if not (folder / "active").exists():
            return execute(backend, plan)
        record("execute", starts=backend.worker_starts)
        if not (folder / "hold").exists():
            return execute(backend, plan)

        def observe(response, emit, **options):
            require(
                options.get("constrained") and backend.active,
                "Expected active reader",
            )
            gate = backend.gate
            record("entered", pending=gate.outstanding())
            (folder / "entered").touch()
            try:
                wait(
                    lambda: (
                        gate.outstanding() == CAPACITY
                        or not (folder / "hold").exists()
                    ),
                    "queue did not fill",
                )
                record("full", pending=gate.outstanding(), **gate.statistics())
                (folder / "full").touch()
                wait(
                    lambda: not (folder / "hold").exists(), "owner not released"
                )
                record(
                    "resume", pressure=pressure(), pending=gate.outstanding()
                )
                return collect(response, emit, **options)
            finally:
                (folder / "hold").unlink(missing_ok=True)

        with patch.object(gguf, "collect", observe):
            return execute(backend, plan)

    with (
        patch.object(memory, "pressure", pressure),
        patch.object(memory.MemoryGuard, "check", admit),
        patch.object(gguf.GgufBackend, "execute", probe),
        patch.object(FusedGate, "release", released),
    ):
        return guarded.worker()


def run(path):
    """Fill one real gate, reject excess, unload at idle and admit fresh work."""
    host = hardware.identity()
    require(
        not path.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and memory.pressure() == 1,
        "Unexpected host or pressure",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        simulated_pressure=True,
        requests={},
        scheduler=sha(config.native_library()),
    )
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(
            os.environ, SCREEN_MAC16="iq1-compact", AX_PRESSURE_PROBE=tmp
        ),
        guarded.warm.study.screen_mac16.server(
            __file__, 16, False, data, expected_draft=False
        ) as client,
    ):
        folder = Path(tmp)
        hold, critical, reserve = (
            folder / k for k in ("hold", "critical", "reserve")
        )

        def send(i):
            case, body, _ = fixture(i)
            response = client.post(case[0], json=body, timeout=150)
            return dict(
                input_sha256=fingerprint(body),
                status=response.status_code,
                wire=response.content.decode("utf-8"),
                retry_after=response.headers.get("retry-after"),
            )

        def sample(key):
            data[key] = previous.inspect(client, data)
            save(path, data)

        def save_result(i, row):
            data["requests"][str(i)] = row
            save(path, data)
            print(i, row["status"], flush=True)

        try:
            sample("initial")
            data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
            (folder / "active").touch()
            hold.touch()
            with ThreadPoolExecutor(max_workers=CAPACITY) as pool:
                pending = [pool.submit(send, 0)]
                try:
                    wait((folder / "entered").exists, "no active owner")
                    pending.extend(
                        pool.submit(send, i) for i in range(1, CAPACITY)
                    )
                    wait((folder / "full").exists, "did not reach capacity")
                    save_result(CAPACITY, send(CAPACITY))
                    critical.touch()
                finally:
                    hold.unlink(missing_ok=True)
                for i, work in enumerate(pending):
                    save_result(i, work.result(timeout=160))
                wait(
                    lambda: (
                        previous.inspect(client, data)["guard"]["last_unload"]
                        == "system_pressure"
                    ),
                    "no idle unload",
                )
                sample("unloaded")
                critical.unlink()
                reserve.touch()
                try:
                    save_result(17, send(17))
                    sample("denied")
                finally:
                    reserve.unlink()
                require(memory.pressure() == 1, "Host under pressure")
                (folder / "restart").touch()
                restarts = [pool.submit(send, i) for i in (18, 19)]
                for i, work in enumerate(restarts, 18):
                    save_result(i, work.result(timeout=160))
                sample("restored")
                data["restored_metal_sha256"] = guarded.warm.verify(
                    guarded.FOLDER, 2048
                )
        finally:
            for flag in (hold, critical, reserve):
                flag.unlink(missing_ok=True)
            if (folder / "events").exists():
                data["events"] = [
                    json.loads(line)
                    for line in (folder / "events").read_text().splitlines()
                ]
            save(path, data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    run(Path(sys.argv[1]))
