"""Exercise local launch failures without real models or a login job."""

import json
import time
from types import SimpleNamespace

import pytest
from test_studio import login

from evoninfer import setup_plan, setup_runtime, startup

IQ2 = dict(
    intent="serve",
    variant="GGUF UD-IQ2_XXS",
    slots=1,
    context=16384,
    draft=False,
    total_mib=0,
    download_workers=4,
)


@pytest.fixture
def offline(system, monkeypatch):
    system.store.set("local_endpoint", system.url)
    engine = system.studio.setup

    def unavailable(*args, **kwargs):
        raise ConnectionError("secret")

    monkeypatch.setattr(engine.connection, "request", unavailable)
    monkeypatch.setattr(
        startup.hardware,
        "identity",
        lambda: dict(
            chip="Apple M3 Pro",
            os="macOS 26.1",
            arch="arm64",
            ram_bytes=32 << 30,
            gpu_cores=18,
            serial="secret",
        ),
    )
    monkeypatch.setattr(setup_runtime, "occupied", lambda port: False)
    return engine


def test_review_is_visible_across_menu_and_console_and_clears(
    system, offline, monkeypatch
):
    with login(system) as c:
        result = c.post("/api/local-server", json={"action": "start"}).json()
        assert result["review_required"]
        assert result["diagnostic"]["code"] == "EVON-SRV-001"
        system.store.set("setup_last_ready", {"choice": IQ2})
        monkeypatch.setattr(
            setup_plan,
            "review",
            lambda *args: dict(
                blocks=["private path /Users/secret"],
                block_reasons=[7],
                budget=24 << 30,
                choice=IQ2 | dict(library="/Users/secret"),
            ),
        )
        receipt = c.post("/api/engine/start", json={}).json()["diagnostic"]
        assert receipt["code"] == "EVON-SRV-007"
        assert receipt["memory_gib"] == 32 and receipt["budget_mib"] == 24576
        status = c.get("/api/local-server").json()
        assert status["startup"] == dict(state="review", diagnostic=receipt)
        assert "secret" not in json.dumps(status)
        assert offline.startup_status({}, True) is None
        assert c.get("/api/local-server").json()["startup"] is None


@pytest.mark.parametrize("code", [1, -9, 0])
def test_early_worker_exit_is_durable(system, offline, monkeypatch, code):
    plan = dict(
        choice=IQ2,
        token="test",
        snapshots=[],
        endpoint=system.url,
        blocks=[],
        experimental=False,
        budget=24 << 30,
    )
    monkeypatch.setattr(setup_plan, "review", lambda *args: plan)
    monkeypatch.setattr(
        offline, "_launch", lambda *args: SimpleNamespace(poll=lambda: code)
    )
    with login(system) as c:
        assert c.post(
            "/api/setup/start", json=dict(choice=IQ2, token="test")
        ).is_success
        offline.thread.join(3)
        job = c.get("/api/setup/job").json()["job"]
        assert job["state"] == "failed"
        diag = job["diagnostic"]
        assert diag["code"] == "EVON-SRV-010" and diag["exit_code"] == code
        assert diag["weights"] == IQ2["variant"]
        assert (
            c.get("/api/local-server").json()["startup"]["diagnostic"] == diag
        )
        assert not system.store.setting("setup_last_ready")


@pytest.mark.parametrize(
    ("policy", "elapsed", "reason"),
    [
        (dict(loaded=True, pid=None, last_exit=78), 1, 12),
        (dict(loaded=False), 1, 12),
        (dict(loaded=True, pid=42, last_exit=1), 601, 11),
    ],
)
def test_background_needs_readiness(
    system, offline, monkeypatch, policy, elapsed, reason
):
    service = offline.background
    service.config.write_text("{}")
    monkeypatch.setattr(service, "status", lambda: {"enabled": True, **policy})
    monkeypatch.setattr(service, "start", service.status)
    with login(system) as c:
        assert c.post("/api/engine/start", json={}).json()["background"]
        current = system.store.setting("server_start")
        assert current["state"] == "starting"
        assert (
            offline.startup_status(
                dict(loaded=True, pid=42, last_exit=1), False
            )
            == current
        )
        system.store.set(
            "server_start", current | dict(started=int(time.time()) - elapsed)
        )
        receipt = c.get("/api/local-server").json()["startup"]
        assert receipt["diagnostic"]["code"] == f"EVON-SRV-{reason:03d}"
        assert receipt == c.get("/api/local-server").json()["startup"]
        assert offline.startup_status(policy, True) is None


def test_start_exception_preserves_http_status_and_redacts_details(
    system, offline, monkeypatch
):
    def failed():
        raise RuntimeError("secret-token /Users/private")

    monkeypatch.setattr(offline, "start_saved", failed)
    with login(system) as c:
        bad = c.post("/api/engine/start", json={})
        assert bad.status_code == 500
        assert "secret" not in bad.text and "private" not in bad.text
        diag = bad.json()["error"]["diagnostic"]
        assert diag["code"] == "EVON-SRV-018"
        assert (
            c.get("/api/local-server").json()["startup"]["diagnostic"] == diag
        )
        assert (
            c.post(
                "/api/engine/report-issue", json={"url": "https://example.org"}
            ).status_code
            == 403
        )
        assert c.post("/api/engine/report-issue", json={}).status_code == 403


def test_only_validated_fields_in_public_diagnostic(monkeypatch):
    monkeypatch.setattr(
        startup.hardware,
        "identity",
        lambda: dict(chip="secret", os="macOS 26\nsecret", gpu_cores="secret"),
    )
    diagnostic = startup.failure(
        ValueError("secret"),
        "Testing agent tools",
        {
            "choice": dict(
                variant="secret",
                context="secret",
                library="secret",
                draft="secret",
            )
        },
    )
    assert diagnostic["code"] == "EVON-SRV-015"
    assert "secret" not in json.dumps(diagnostic)


def test_launchctl_failure_does_not_break_settings_or_leak_stderr(
    system, offline, monkeypatch
):
    def denied():
        raise ValueError("private launchctl output")

    monkeypatch.setattr(offline.background, "status", denied)
    with login(system) as c:
        assert c.get("/api/settings").json()["background"]["inspection_failed"]
        status = c.get("/api/local-server").json()
        assert status["startup"]["diagnostic"]["code"] == "EVON-SRV-012"
        reply = c.post("/api/engine/start", json={})
        assert reply.json()["error"]["diagnostic"]["code"] == "EVON-SRV-012"
        assert "private launchctl" not in reply.text


def test_login_crash_without_manual_start_is_visible(offline):
    status = offline.startup_status(
        dict(loaded=True, pid=None, last_exit=78), False
    )
    assert status["diagnostic"]["exit_code"] == 78
    assert status["diagnostic"]["code"] == "EVON-SRV-012"


def test_native_report_opens_only_the_fixed_form(system, monkeypatch):
    import subprocess

    from evoninfer import studio

    system.studio.menu_key = "test-menu"
    monkeypatch.setattr(studio.sys, "platform", "darwin")
    opened = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kw: opened.append(command)
    )
    with login(system) as c:
        assert (
            c.post(
                "/api/engine/report-issue", json={"url": "https://example.com"}
            ).status_code
            == 403
        )
        assert not opened
        assert c.post("/api/engine/report-issue", json={}).is_success
        assert opened == [["/usr/bin/open", startup.ISSUE_URL]]
