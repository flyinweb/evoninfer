"""Exercise service ownership, private launch inputs and the native menu boundary."""

import json
import plistlib
from types import SimpleNamespace

import httpx
from conftest import wait_for_usage

from evoninfer import background, keys
from evoninfer.background import BackgroundService, launch_spec
from evoninfer.store import Store


def test_launchd_uses_one_private_job_and_manual_stop_cancels_login(
    tmp_path, monkeypatch
):
    home = tmp_path / "private"
    monkeypatch.setenv("EVONINFER_HOME", str(home))
    monkeypatch.setattr(background.sys, "platform", "darwin")
    store = Store()
    service = BackgroundService(store)
    service.plist = tmp_path / "LoginAgents" / (service.label + ".plist")
    live = set()

    def ctl(action, target, *args):
        if action == "bootstrap":
            assert not live
            live.add(service.target)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if action == "bootout":
            live.remove(target)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(
            returncode=0 if target in live else 113,
            stdout="\tpid = 42\n",
            stderr="",
        )

    monkeypatch.setattr(service, "_ctl", ctl)
    secret = "test-credential-for-owner"
    info = {"command": ["/bin/sh"], "env": {}}
    spec = launch_spec(
        info,
        [],
        {
            "NANO_TARGET_DIR": "/test/model",
            "EVONINFER_API_KEY": secret,
            "EVONWORK_WINDOW_LIFELINE_FD": "0",
        },
        store,
    )
    assert service.start(spec)["pid"] == 42
    assert service.start(spec)["pid"] == 42
    launch = plistlib.loads(service.plist.read_bytes())
    assert launch["RunAtLoad"] and launch["KeepAlive"] == {
        "SuccessfulExit": False
    }
    assert launch["ThrottleInterval"] >= 10
    assert secret.encode() not in service.plist.read_bytes()
    assert "LIFELINE" not in service.config.read_text()
    assert service.config.stat().st_mode & 0o077 == 0
    assert service.stop()["enabled"] and not live and not service.plist.exists()
    assert not service.stop(disable=True)["enabled"]


def test_menu_uses_a_scoped_credential_and_excludes_its_own_requests(system):
    base = f"http://127.0.0.1:{system.studio.server_port}"
    system.store.set("local_endpoint", system.url)
    menu_key = "menu-only-test-credential"
    system.studio.menu_key = menu_key
    with httpx.Client(base_url=base, trust_env=False) as client:
        assert client.get("/api/local-server").status_code == 401
        client.headers["Authorization"] = "Bearer " + menu_key
        assert client.get("/api/settings").status_code == 401
        assert (
            client.post(
                "/api/local-server", json={"action": "delete"}
            ).status_code
            == 400
        )
        before = client.get("/api/local-server").json()
        assert before["online"] and before["open_connections"] == 0
        key = keys.issue(system.store, "Studio desk")
        with httpx.Client(trust_env=False) as user:
            response = user.get(
                system.url + "/models",
                headers={"Authorization": "Bearer " + key["key"]},
            )
            assert response.status_code == 200
            denied = user.get(
                system.url[:-3] + "/nano/service-summary",
                headers={"Authorization": "Bearer " + key["key"]},
            )
            assert denied.status_code == 403
        expected = before["totals"]["requests"] + 1
        after = wait_for_usage(
            lambda: client.get("/api/local-server").json(),
            lambda snapshot: snapshot["totals"]["requests"] == expected,
        )
        assert (
            client.get("/api/local-server").json()["totals"] == after["totals"]
        )
        assert {"name": "Studio desk", "requests": 1} in after["keys"]
        assert key["key"] not in json.dumps(after)


def test_unverified_background_selection_preserves_last_good_launch(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path))
    service = BackgroundService(Store())
    service.plist = tmp_path / "job.plist"
    previous = {"args": ["--gguf-prefill", "standard"]}
    candidate = {"args": ["--gguf-recirculation"]}
    service.remember(candidate)
    service.restore_unverified(candidate, previous)
    assert json.loads(service.config.read_bytes()) == previous
    service.restore_unverified(candidate, None)
    assert service.config.is_file()
    service.restore_unverified(previous, None)
    assert not service.config.exists()
