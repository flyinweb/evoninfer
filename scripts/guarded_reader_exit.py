"""AX-04/05. Interrupt only the disposable reader owned by an isolated test API."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import guarded_recovery as recovery
import httpx
import measure_guarded_mma as guarded
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save

from evoninfer import hardware, memory
from evoninfer.engine import gguf


def cases():
    """Use different inert inputs before and after each mid-generation exit."""
    for route in ("/v1/chat/completions", "/v1/responses"):
        for stream in (False, True):
            for fault in (True, False):
                kind = "agent" if stream == fault else "code"
                yield route, stream, kind, fault


def fixture(index, case):
    """Hold the answer contract fixed across all fault and recovery probes."""
    route, stream, kind, _ = case
    return recovery.request(100 + index, route, stream, kind, "recover")


def interrupt(reader, response, trace):
    """Cut the actual child after the original collector consumes a content frame."""
    cut = False
    for line in response:
        yield line
        if cut or not line.startswith(b"data:"):
            continue
        choices = json.loads(line[5:]).get("choices") or []
        if not choices or not choices[0].get("delta", {}).get("content"):
            continue
        process = reader.process
        require(
            process.poll() is None
            and Path(process.args[0]).samefile(guarded.FOLDER / "llama-server")
            and Path(process.args[process.args.index("--model") + 1]).samefile(
                guarded.EXPERT
            )
            and reader.socket == process.args[process.args.index("--host") + 1]
            and not choices[0].get("finish_reason"),
            "Not the active study reader",
        )
        process.kill()
        code = process.wait(timeout=10)
        trace.update(content_seen=True, exit_code=code)
        cut = True


def worker():
    """Instrument the local Python transport. Never signal a PID from diagnostics."""
    folder = Path(os.environ["AX_EXIT_PROBE"])
    collect = gguf.collect
    execute = gguf.GgufBackend.execute

    def probe(backend, plan):
        marker = folder / "armed"
        if not marker.exists():
            return execute(backend, plan)
        index = int(marker.read_text())
        trace = dict(index=index, streams=0, executions=1)
        log = folder / f"{index}.json"
        if log.exists():
            trace["executions"] += json.loads(log.read_text())["executions"]
            save(log, trace)
            raise ValueError("Unexpected request replay")
        save(log, trace)

        def observe(response, emit, **options):
            trace["streams"] += 1
            require(
                emit is None and options.get("constrained"),
                "Expected a strict receipt",
            )
            if list(cases())[index][-1]:
                response = interrupt(backend.native, response, trace)
            return collect(response, emit, **options)

        try:
            with patch.object(gguf, "collect", observe):
                return execute(backend, plan)
        finally:
            save(log, trace)

    with patch.object(gguf.GgufBackend, "execute", probe):
        return guarded.worker()


def inspect(client, data):
    """Record only bounded counters and the guard, never socket names or credentials."""
    info = client.get("/nano/diagnostics").raise_for_status().json()
    guard = info["memory_guard"]
    require(
        info["runtime_id"] == data["startup"]["runtime_id"]
        and memory.pressure() == 1
        and not guard["blocked"]
        and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
        "Changed service, pressure or memory guard",
    )
    return dict(
        live=bool(info["worker_pid"]),
        starts=info["worker_starts"],
        failures=info["failures"],
        guard=guard,
    )


def run(path):
    """Exercise one API and the exact replacement readers without a second client."""
    host = hardware.identity()
    require(
        not path.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and memory.pressure() == 1,
        "Unexpected host or memory pressure",
    )
    data = dict(host=host, simulated_ram=True, rows=[])
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.dict(os.environ, SCREEN_MAC16="iq1-compact", AX_EXIT_PROBE=tmp),
        guarded.warm.study.screen_mac16.server(
            __file__, 16, False, data, expected_draft=False
        ) as client,
    ):
        folder = Path(tmp)
        marker = folder / "armed"
        try:
            data["initial"] = inspect(client, data)
            data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
            for i, case in enumerate(cases()):
                body, _ = fixture(i, case)
                row = dict(case=case, input_sha256=fingerprint(body))
                data["rows"].append(row)
                marker.write_text(str(i))
                try:
                    response = client.post(case[0], json=body, timeout=150)
                    row.update(
                        status=response.status_code,
                        wire=response.content.decode("utf-8"),
                    )
                except httpx.HTTPError as exc:
                    row["transport_error"] = type(exc).__name__
                finally:
                    marker.unlink()
                row["after"] = inspect(client, data)
                log = folder / f"{i}.json"
                row["trace"] = (
                    json.loads(log.read_text()) if log.exists() else {}
                )
                if row["after"]["live"]:
                    row["metal_sha256"] = guarded.warm.verify(
                        guarded.FOLDER, 2048
                    )
                save(path, data)
                print(i, case, row.get("status"), row["trace"], flush=True)
                require(
                    row["after"]["live"] != case[-1],
                    "Unexpected reader lifecycle",
                )
        finally:
            save(path, data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    run(Path(sys.argv[1]))
