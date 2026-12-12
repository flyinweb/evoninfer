"""Verify an installed EvonInfer server across launcher exit, crash and operator stop."""

import json
import os
import secrets
import signal
import socket
import subprocess
import time

from evoninfer.connection import Connection


def await_ready(connection, previous=None):
    """Wait for an authenticated response from a fresh process generation."""
    deadline = time.monotonic() + 95
    while time.monotonic() < deadline:
        try:
            value = connection.request("/nano/service-summary", timeout=2)
            if (
                value.get("background_service")
                and value["runtime_id"] != previous
            ):
                return value
        except ConnectionError:
            pass
        time.sleep(0.3)
    raise RuntimeError(
        "The background engine did not become ready after its launch or crash."
    )


def check(command, home, target, draft, extra_env=None):
    """Exercise the shipping CLI, system login domain and real target on a private port."""
    from evoninfer.client import Client

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    key = secrets.token_urlsafe(32)
    env = dict(
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        HOME=str(home),
        LANG="en_US.UTF-8",
        EVONINFER_HOME=str(home / "state"),
        EVONINFER_API_KEY=key,
        NANO_TARGET_DIR=str(target),
        NANO_DRAFT_DIR=str(draft),
        HF_HUB_OFFLINE="1",
        **(extra_env or {}),
    )

    def cli(*args):
        run = subprocess.run(
            [*command, *args],
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
        )
        if run.returncode:
            raise RuntimeError("Service command failed: " + run.stderr[-500:])
        return json.loads(run.stdout)

    conn = Connection(f"http://127.0.0.1:{port}/v1", key)

    def ask():
        reply = Client(
            *conn.credentials(), "background-qualification", effort="off"
        ).turn([{"role": "user", "content": "Reply only with 42."}], cap=32)
        return (reply.get("content") or "").strip()

    try:
        cli(
            "serve",
            "--background",
            "--port",
            str(port),
            "--context",
            "16384",
            "--slots",
            "4",
            "--agent-profile",
            "throughput",
        )
        first = await_ready(conn)
        before = ask()
        status = cli("service", "status")
        pid = status["pid"]
        if not pid or before != "42":
            raise ValueError(
                "The managed API did not generate after its launcher exited."
            )
        os.kill(pid, signal.SIGKILL)
        second = await_ready(conn, first["runtime_id"])
        next_pid = cli("service", "status")["pid"]
        after = ask()
        if next_pid == pid or after != "42":
            raise ValueError(
                "A new process must answer after the original is killed."
            )
        final = cli("service", "stop")
        if final["loaded"] or final["installed"]:
            raise ValueError(
                "The intentionally stopped login job is still installed."
            )
        time.sleep(11)
        if cli("service", "status")["loaded"]:
            raise ValueError("The deliberately stopped service started again.")
        try:
            conn.request("/health", timeout=1)
        except ConnectionError:
            pass
        else:
            raise ValueError("The listener survived the intentional stop.")
        return dict(
            launcher_exit_answer=before,
            recovered_answer=after,
            runtime_before=first["runtime_id"],
            runtime_after=second["runtime_id"],
            managed_pid_changed=True,
            manual_stop_survived_throttle=True,
            agent_profile="throughput",
        )
    finally:
        cli("service", "disable")
