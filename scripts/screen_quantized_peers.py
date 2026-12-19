"""Measure first attempts on private, single-process Mac inference servers."""

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import measure_agent_32k as study
import tool_accuracy as gate
import tool_qualification as policy
from agent_32k_cases import KINDS, fingerprint, fixture, payload
from check_agent_32k import require, validate_turns
from perf_journal import save
from screen_splash import merge_calls

from evoninfer import hardware, memory

LITE = Path(".build/litert-eval").resolve()


def launch(name, port):
    """Only launch the isolated model import, without reading personal configuration."""
    require(name == "litert", "Unknown model")
    args = [
        LITE / "bin/litert-lm",
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    model = "qwen4-35b-a3b"
    require(
        (LITE / f"home/.litert-lm/models/{model}/model.litertlm").samefile(
            LITE / f"{model}-q2.litertlm"
        ),
        "Unexpected model",
    )
    return (
        args,
        dict(os.environ, HOME=str(LITE / "home")),
        dict(model=model + ",gpu,32768", reasoning_effort="none"),
    )


def monitor(proc, stats, stop):
    """Observe both macOS counters. Interrupt only our worker on pressure."""
    while not stop.wait(0.1) and proc.poll() is None:
        footprint, rss = memory.usage_bytes(proc.pid)
        if footprint and rss:
            stats["samples"] += 1
            stats["footprint"] = max(stats["footprint"], footprint)
            stats["resident"] = max(stats["resident"], rss)
        if (
            memory.pressure() != 1
            or max(stats["footprint"], stats["resident"]) > 32 << 30
        ):
            stats["blocked"] = True
            proc.kill()
            return


def detail(exc):
    """Keep diagnostics bounded and strip the local working directory."""
    if (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.is_stream_consumed
    ):
        return (
            str(exc.response.status_code)
            + " "
            + exc.response.text[:300].replace(str(Path.cwd()), "<root>")
        )
    return (
        type(exc).__name__ + " " + str(exc).replace(str(Path.cwd()), "<root>")
    )[:300]


def measure(client, options, data, persist, check, *, full=False):
    """Measure a fixed 32K workload and strict first-call semantics independently."""
    ask = study.ask

    def request(client, body, row):
        text, parts = ask(client, dict(body, **options), row)
        return text, merge_calls(parts)

    for kind in KINDS:
        case = dict(kind=kind, passed=False, calls=[])
        data["long"].append(case)
        persist()
        try:
            with patch.object(study, "ask", request):
                study.run_case(client, case, persist)
            validate_turns(
                case,
                fingerprint(dict(payload(kind, *fixture(kind)), **options)),
            )
        except Exception as exc:
            case.update(passed=False, error=detail(exc))
        persist()
        print(kind, case, flush=True)
        check()
    expected = gate.cohort()
    rows = data["tools"]
    for key, body, answer in expected:
        wire = dict(body, **options, stream=False)
        row = dict(
            id=key,
            fixture_sha256=fingerprint(body),
            input_sha256=fingerprint(wire),
        )
        rows.append(row)
        persist()
        try:
            result = client.post("/v1/chat/completions", json=wire)
            choice = result.raise_for_status().json()["choices"][0]
            row.update(
                finish=choice.get("finish_reason"),
                tool_calls=choice["message"].get("tool_calls"),
            )
        except Exception as exc:
            row.update(error=detail(exc))
        row["reason"] = gate.verdict(row, answer)
        data["score"] = policy.score(rows, expected)
        persist()
        print(key, row["reason"], data["score"], flush=True)
        check()
        require(
            len(rows) < 3 or not all("error" in r for r in rows[-3:]),
            "Three consecutive transport errors",
        )
        if not full and len(rows) >= 25 and policy.unreachable(data["score"]):
            break


def main(name, output):
    """Never take over an existing process or treat a quality screen as a release."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["chip"] == "Apple M2 Max"
        and host["ram_bytes"] == 96 << 30
        and memory.pressure() == 1,
        "Host or output",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args, env, options = launch(name, port)
    stats = dict(footprint=0, resident=0, samples=0, blocked=False)
    data = dict(
        host=host, name=name, options=options, memory=stats, long=[], tools=[]
    )

    def persist():
        save(output, data)

    persist()
    with (
        open(f".build/{name}-server.log", "ab") as log,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=600
        ) as client,
    ):
        proc = subprocess.Popen(
            args,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        stop = threading.Event()
        thread = threading.Thread(
            target=monitor, args=(proc, stats, stop), daemon=True
        )
        thread.start()
        try:
            until = time.monotonic() + 180
            while time.monotonic() < until and proc.poll() is None:
                try:
                    if client.get("/v1/models", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError("Model server unavailable")
            measure(
                client,
                options,
                data,
                persist,
                lambda: require(proc.poll() is None, "Worker exited"),
            )
        except Exception as exc:
            data["error"] = detail(exc)
            raise
        finally:
            stop.set()
            thread.join()
            data["unexpected_exit"] = proc.poll()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            persist()


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
