"""Cover profile persistence, process ownership, footprint control and trace clocks."""

import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from evoninfer import instance, memory, preferences, telemetry
from evoninfer.store import Store


def test_server_closes_once_on_repeated_shutdown_signals(monkeypatch):
    from evoninfer.cli import _serve

    handlers = {}
    monkeypatch.setattr(
        signal, "signal", lambda sig, fn: handlers.update({sig: fn})
    )
    events = []

    def stop():
        events.append("request")
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGTERM):
            handlers[sig](sig, None)

    server = SimpleNamespace(
        handle_request=stop, server_close=lambda: events.append("closed")
    )
    _serve(server, before_close=lambda: events.append("released"))
    assert events == ["request", "closed", "released"]


def test_desktop_console_exits_when_window_pipe_closes(tmp_path):
    state = tmp_path / "desktop"
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "evoninfer",
            "console",
            "--port",
            "0",
            "--desktop",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=dict(
            os.environ,
            EVONINFER_HOME=str(state),
            EVONWORK_WINDOW_LIFELINE_FD="0",
        ),
    ) as child:
        try:
            # The desktop host gives a cold console 45 seconds to report readiness.
            # The shutdown deadline starts only after that same handshake.
            assert select.select([child.stdout], [], [], 45)[0], (
                "Desktop console did not report readiness within the host startup window"
            )
            assert json.loads(child.stdout.readline())["launch_url"].startswith(
                "http://127.0.0.1:"
            )
            child.stdin.close()
            assert child.wait(timeout=10) == 0
            assert not list(state.glob("console-*.json"))
        finally:
            if child.poll() is None:
                child.kill()


def test_profile_precedence_conflicts_and_validation(tmp_path, monkeypatch):
    store = Store(tmp_path / "preferences.db")
    value = preferences.read(store)
    value["profile"].update(hot_mib=2048, total_mib=65536, disk_mib=0)
    saved = preferences.save(store, value)
    assert preferences.read(Store(store.path)) == saved
    with pytest.raises(ValueError, match="another window"):
        preferences.save(store, value)
    for change in (
        dict(hot_mib=True),
        dict(max_tokens=saved["profile"]["context"]),
        dict(disk_mib=-1),
    ):
        with pytest.raises(ValueError):
            preferences.validate(saved["profile"] | change)
    for name in preferences.ENV.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NANO_PREFIX_HOT_MIB", "4096")
    actual = preferences.launch(store, SimpleNamespace(slots=2))
    assert (actual["hot_mib"], actual["slots"], actual["total_mib"]) == (
        4096,
        2,
        65536,
    )


def test_process_lease_survives_profiles_releases_after_forced_exit(tmp_path):
    target = tmp_path / "synthetic-model"
    target.mkdir()
    code = """
from pathlib import Path
import signal,sys
from evoninfer.instance import model_lease
with model_lease(Path(sys.argv[1]),name="fixture-engine",directory=Path(sys.argv[2])):
 print("ready",flush=True)
 signal.pause()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(target), str(tmp_path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "ready"
        with (
            pytest.raises(ValueError, match="already has an evoninfer owner"),
            instance.model_lease(
                target, name="fixture-engine", directory=tmp_path
            ),
        ):
            pass
    finally:
        proc.kill()
        proc.wait(timeout=5)
        proc.stdout.close()
    with instance.model_lease(
        target, name="fixture-engine", directory=tmp_path
    ):
        pass


def test_native_process_scan_covers_legacy_worker(tmp_path, monkeypatch):
    target = tmp_path / "weights with spaces"

    def ps(args, **kwargs):
        listing = "  991 /private/test dir/nano\n  123 /usr/bin/other\n"
        command = f"/private/test dir/nano session {target} --context 4096\n"
        return SimpleNamespace(stdout=listing if "-axo" in args else command)

    monkeypatch.setattr(instance.subprocess, "run", ps)
    with (
        pytest.raises(ValueError, match="991"),
        instance.model_lease(target, directory=tmp_path),
    ):
        pass


def test_budget_terminates_captured_worker_and_refuses_reloads(monkeypatch):
    killed = threading.Event()
    process = SimpleNamespace(
        pid=991, poll=lambda: 0 if killed.is_set() else None, kill=killed.set
    )
    fake = SimpleNamespace(
        native=SimpleNamespace(process=process),
        memory={"metal_allocated_bytes": 40},
        active=True,
        unload_if_idle=lambda **kwargs: False,
    )
    monkeypatch.setattr(
        memory, "footprint", lambda pid: 30 if pid == os.getpid() else 20
    )
    guard = memory.MemoryGuard(fake, 60)
    try:
        assert killed.wait(2)
        assert guard.snapshot()["peak_bytes"] == 70
        assert guard.snapshot()["last_unload"] == "memory_budget"
        with pytest.raises(ValueError, match="budget"):
            guard.check()
    finally:
        guard.close()


def test_idle_releases_only_quiescent_worker(monkeypatch):
    unloaded = threading.Event()
    fake = SimpleNamespace(
        native=SimpleNamespace(
            process=SimpleNamespace(pid=1, poll=lambda: None)
        ),
        memory={},
        active=False,
        gate=SimpleNamespace(outstanding=lambda: 0),
    )

    def release():
        fake.native = None
        unloaded.set()
        return True

    fake.unload_if_idle = release
    monkeypatch.setattr(memory, "footprint", lambda pid: 2 if pid else None)
    guard = memory.MemoryGuard(fake, 300, 0.1)
    try:
        assert unloaded.wait(2)
        assert guard.snapshot()["last_unload"] == "idle_timeout"
    finally:
        guard.close()


def test_shared_clock_spans_and_legacy_diagnostics(system):
    trace = telemetry.Measurement("/v1/responses")
    trace.enabled = True

    class Backend:
        def execute(self, plan):
            begin = telemetry.clock()
            time.sleep(0.003)
            telemetry.native_phases(
                {
                    "prefill_started": begin,
                    "prefill_seconds": 0.001,
                    "decode_started": begin + 0.001,
                    "decode_seconds": 0.001,
                }
            )
            return 42

    assert trace.execute(Backend(), {}) == 42
    assert {s["phase"] for s in trace.data["spans"]} == {
        "prefill",
        "decode",
        "inference",
    }
    assert all(
        0 <= s["start_ms"] <= s["end_ms"] <= trace.ms()
        for s in trace.data["spans"]
    )
    system.store.set(
        "native",
        {"runtime_id": "old", "metal_allocated_bytes": 999, "sampled_at": 100},
    )
    r = httpx.get(
        system.url[:-3] + "/evoninfer/diagnostics",
        headers={"Authorization": "Bearer " + system.key},
    ).json()
    assert r["native"] == {} and r["previous_native_sample_at"] == 100


def test_studio_settings_private_and_durable(system):
    header = {"X-Nano-UI": "1"}
    assert httpx.get(system.base + "/api/settings").status_code == 401
    with httpx.Client(base_url=system.base, headers=header) as c:
        assert c.post(
            "/api/session", json={"ticket": system.studio.sessions.ticket()}
        ).is_success
        data = c.get("/api/settings").json()
        assert system.key not in str(data)
        assert data["material"] == "system"
        assert c.post(
            "/api/settings/material", json={"material": "solid"}
        ).is_success
        assert (
            c.post(
                "/api/settings/material", json={"material": "unrecognized"}
            ).status_code
            == 400
        )
        assert c.get("/api/settings").json()["material"] == "solid"
        data["profile"]["total_mib"] = 65536
        assert c.post(
            "/api/settings",
            json={"profile": data["profile"], "revision": data["revision"]},
        ).is_success
        assert c.get("/api/settings").json()["profile"]["total_mib"] == 65536
        assert c.post("/api/local-key", json={}).status_code == 403
        system.store.set("local_endpoint", system.url)
        assert c.post("/api/local-key", json={}).json()["key"] == system.key
        assert (
            c.post(
                "/api/settings", json={"profile": {"key": "excluded"}}
            ).status_code
            == 400
        )


def test_named_keys_are_scoped_revocable_and_never_listed_in_plaintext(system):
    system.store.set("local_endpoint", system.url)
    with httpx.Client(base_url=system.base, headers={"X-Nano-UI": "1"}) as ui:
        assert ui.post(
            "/api/session", json={"ticket": system.studio.sessions.ticket()}
        ).is_success
        issued = ui.post("/api/keys", json={"name": "Pi laptop"}).json()
        token = issued["key"]
        headers = {"Authorization": "Bearer " + token}
        assert httpx.get(system.url + "/models", headers=headers).is_success
        assert (
            httpx.get(
                system.url[:-3] + "/evoninfer/keys", headers=headers
            ).status_code
            == 403
        )
        assert (
            httpx.get(
                system.url[:-3] + "/evoninfer/traces", headers=headers
            ).status_code
            == 403
        )
        assert httpx.post(
            system.url + "/chat/completions",
            headers=headers,
            json={
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Say 42"}],
            },
        ).is_success
        rows = ui.get("/api/keys").json()["items"]
        assert (
            len(rows) == 1
            and rows[0]["last_used"]
            and rows[0]["name"] == "Pi laptop"
        )
        assert token not in str(rows) and token not in str(
            ui.get("/api/settings").json()
        )
        assert token.encode() not in system.store.path.read_bytes()
        assert ui.delete("/api/keys/" + issued["id"]).is_success
        assert (
            httpx.get(system.url + "/models", headers=headers).status_code
            == 401
        )
        assert ui.delete("/api/keys/" + issued["id"]).status_code == 404
        assert httpx.get(
            system.url + "/models",
            headers={"Authorization": "Bearer " + system.key},
        ).is_success
