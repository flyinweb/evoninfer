"""Screen experimental readers in isolated processes with a real 12 GiB guard."""

import json
import os
import secrets
import selectors
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import measure_agent_32k as study
from agent_32k_cases import KINDS, WINDOW
from check_agent_32k import require, validate_case
from perf_journal import ROOT, save, sha

from evoninfer import config, hardware, memory, model_files, selfcheck
from evoninfer import paged_model as pm
from evoninfer.store import Store

ARMS = ("iq1-compact", "iq1-draft", "iq2-q8")
DRAFT = ROOT / ".build/iq1-lab"
LIMIT = 12 << 30


@contextmanager
def server(driver, tier, target_only, arm, *, expected_draft):
    """Launch independently of the frozen 32K driver, which requires draft-free IQ1."""
    with tempfile.TemporaryDirectory() as temp, socket.socket() as sock:
        root = Path(temp)
        (root / "models").symlink_to(config.state_dir() / "models")
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        token = secrets.token_urlsafe(32)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("NANO_", "EVONINFER_"))
        }
        env.update(EVONINFER_HOME=temp, EVONINFER_API_KEY=token)
        args = [
            sys.executable,
            driver,
            "--worker",
            str(tier),
            "serve",
            "--context",
            str(WINDOW),
            "--port",
            str(port),
            "--slots",
            "1",
        ]
        if target_only:
            args.append("--no-draft")
        proc = subprocess.Popen(
            args, env=env, stdout=subprocess.PIPE, text=True
        )
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(600):
                    raise TimeoutError("startup")
                ready = proc.stdout.readline()
            receipts = Store(root / "workspace.sqlite3").setting(
                selfcheck.HISTORY, []
            )
            if receipts:
                arm["startup"] = receipts[0]
            if not ready or not receipts:
                raise ValueError("worker startup failed")
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                headers={
                    "Authorization": "Bearer " + token,
                    "X-Evoninfer-Trace": "on",
                },
                timeout=600,
                trust_env=False,
            ) as client:
                info = client.get("/nano/diagnostics").raise_for_status().json()
                active = arm["startup"]["active"]
                if (
                    arm["startup"]["status"] != "pass"
                    or json.loads(ready)["report_id"] != arm["startup"]["id"]
                    or info["runtime_id"] != arm["startup"]["runtime_id"]
                    or active["context"] != WINDOW
                    or active["slots"] != 1
                    or active["dflash"] != expected_draft
                    or active["engine_limit_bytes"] != tier * 3 // 4 << 30
                ):
                    raise ValueError("active configuration mismatch")
                yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(40)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def worker():
    """Permit an experimental combination only in this private child."""
    name = os.environ["SCREEN_MAC16"]
    require(name in ARMS and sys.argv[2] == "16", "Unexpected arm")
    if name == "iq1-compact":
        sys.argv.extend(["--gguf-prefill", "cold-32k"])
    elif name == "iq1-draft":
        (path,) = pm.files(DRAFT, pm.DRAFT)
        item = model_files.catalog()[pm.DRAFT]["files"][0]
        require("sha256:" + sha(path) == item["digest"], "Draft mismatch")
        sys.argv.extend(["--gguf-draft", str(DRAFT)])
        select = pm.reader

        def draft_reader(host, budget, variant, *, draft, **kwargs):
            require(variant == pm.VARIANT and draft == path, "Wrong draft")
            target = select(host, budget, variant, **kwargs)
            require(target.metal and target.row_mib == 64, "Missing PLE")
            return pm.Reader(variant, True, 64, 512, draft, host["ram_bytes"])

        pm.reader = draft_reader
    else:
        sys.argv.extend(["--gguf-variant", pm.BALANCED])
        pm.MINIMUM = {**pm.MINIMUM, pm.BALANCED: LIMIT}
        configure = pm.Reader.configure

        def q8(reader, argv):
            require(reader.variant == pm.BALANCED, "Wrong target")
            return configure(reader, argv) + [
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
            ]

        pm.Reader.configure = q8
    return study.worker()


def main(output):
    """Keep the startup report, generated arguments and every failed attempt."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38,
        "Use the reference Mac and fresh output",
    )
    data = dict(schema="evoninfer.mac16-screen.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for name in ARMS:
        require(memory.pressure() == 1, "Memory pressure")
        arm = dict(name=name, simulated_ram=True, tier=16, cases=[])
        data["arms"].append(arm)
        persist()
        try:
            with (
                patch.dict(os.environ, SCREEN_MAC16=name),
                server(
                    __file__, 16, False, arm, expected_draft=name == "iq1-draft"
                ) as client,
            ):
                active = arm["startup"]["active"]
                require(
                    active["weights"]
                    == (pm.BALANCED if name == "iq2-q8" else pm.VARIANT)
                    and active["context"] == WINDOW
                    and active["max_tokens"] == 4096
                    and active["engine_limit_bytes"] == LIMIT,
                    "Wrong active profile",
                )
                for kind in KINDS:
                    case = dict(kind=kind, passed=False, calls=[])
                    arm["cases"].append(case)
                    persist()
                    try:
                        study.run_case(client, case, persist)
                        validate_case(case)
                        require(
                            case["calls"][0]["cached"] == 0,
                            "Unexpected prefix hit",
                        )
                    except Exception as exc:
                        case.update(passed=False, error=str(exc)[:160])
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    arm["guard"] = guard
                    persist()
                    print(
                        name,
                        kind,
                        case["passed"],
                        case.get("error"),
                        guard["peak_bytes"],
                        flush=True,
                    )
                    require(
                        not guard["blocked"]
                        and 0
                        < guard["peak_bytes"]
                        <= guard["limit_bytes"]
                        == LIMIT
                        and memory.pressure() == 1,
                        "Memory guard or pressure",
                    )
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print(name, arm["error"], flush=True)
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker())
    main(Path(sys.argv[1]))
