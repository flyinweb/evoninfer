"""Security, storage, limits, cancellation and dataset lifecycle checks."""

import plistlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import pytest

from evoninfer import code_eval, datasets, studio
from evoninfer.config import local_secret
from evoninfer.connection import Connection
from evoninfer.evaluation import Runs


def test_same_release_build_number_is_read_from_the_desktop_bundle(
    tmp_path, monkeypatch
):
    contents = tmp_path / "EvonWork.app/Contents"
    contents.mkdir(parents=True)
    monkeypatch.setattr(studio.sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        studio.sys,
        "executable",
        str(contents / "Resources/evoninfer-client-host"),
    )
    assert studio.client_build() is None
    for build in ("11", "16"):
        (contents / "Info.plist").write_bytes(
            plistlib.dumps(
                {
                    "CFBundleIdentifier": "app.evoninfer.studio",
                    "CFBundleShortVersionString": "0.5.0",
                    "CFBundleVersion": build,
                }
            )
        )
        assert studio.client_build() == build


SAMPLE = {
    "id": "answer-key",
    "name": "Answer key",
    "version": 1,
    "cases": [
        {
            "id": "six-by-seven",
            "kind": "number",
            "prompt": "Multiply 6 by 7.",
            "expected": "42",
        }
    ],
}


@contextmanager
def login(system):
    c = httpx.Client(
        base_url=system.base, headers={"X-Nano-UI": "1"}, timeout=4
    )
    ticket = system.studio.sessions.ticket()
    r = c.post("/api/session", json={"ticket": ticket})
    assert (
        r.status_code == 200
        and "HttpOnly" in r.headers["Set-Cookie"]
        and "SameSite=Strict" in r.headers["Set-Cookie"]
    )
    assert c.post("/api/session", json={"ticket": ticket}).status_code == 401
    try:
        yield c
    finally:
        c.close()


def test_studio_assets_and_boundaries(system):
    assert httpx.get(system.base + "/api/workspace").status_code == 401
    assert (
        httpx.get(system.base + "/")
        .headers["content-security-policy"]
        .startswith("default-src 'self'")
    )
    for name in (
        "app.js",
        "ui.js",
        "views.js",
        "dialogs.js",
        "geist.woff2",
        "style.css",
        "workspace.css",
        "signal.js",
    ):
        assert httpx.get(system.base + "/" + name).status_code == 200
    with login(system) as c:
        assert len(c.get("/api/workspace").json()["datasets"]) == 4
        assert system.key not in c.get("/api/workspace").text
        assert c.get("/api/diagnostics").json()["hardware"]["ram_bytes"] > 0
        c.headers.pop("X-Nano-UI")
        assert c.post("/api/tracing", json={"enabled": True}).status_code == 403


def test_create_run_export_delete(system):
    with login(system) as c:
        assert c.post("/api/datasets", json=SAMPLE).is_success
        assert c.post("/api/datasets", json=SAMPLE).status_code == 409
        assert (
            c.get("/api/datasets/answer-key").json()["cases"] == SAMPLE["cases"]
        )
        assert c.delete("/api/datasets/gsm8k").status_code == 403
        run = c.post(
            "/api/runs", json={"dataset": "answer-key", "limit": 1}
        ).json()["id"]
        system.studio.runner.thread.join(3)
        record = c.get("/api/runs/" + run).json()
        assert record["status"] == "complete" and record["passed"] == 1
        assert (
            len(record["digest"]) == 64
            and record["cases"][0]["requests"][0]["id"]
        )
        assert c.delete("/api/datasets/answer-key").is_success
        assert c.get("/api/datasets/answer-key").status_code == 404
        assert c.get("/api/runs/" + run).json() == record


def test_cancel_and_recovery(system):
    system.backend.resume.clear()
    runner = system.studio.runner
    key = runner.start("agent-tools", 2)
    assert system.backend.entered.wait(2)
    second = Runs(system.store, system.url, system.key)
    with pytest.raises(BlockingIOError):
        second.start("gsm8k", 1)
    second.cancel(key)
    system.backend.resume.set()
    runner.thread.join(3)
    assert system.store.get("runs", key)["status"] == "cancelled"
    system.store.record("runs", dict(id="orphan", status="running"))
    Runs(system.store, system.url, system.key)
    assert system.store.get("runs", "orphan")["status"] == "interrupted"


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "../name"},
        {"id": "gsm8k"},
        {"version": True},
        {"cases": []},
        {"unknown": "field"},
        {"cases": SAMPLE["cases"] * 2},
        {"cases": [{**SAMPLE["cases"][0], "kind": "code"}]},
        {"cases": [{**SAMPLE["cases"][0], "expected": "nan"}]},
    ],
)
def test_invalid_dataset(changes):
    with pytest.raises(ValueError):
        datasets.validate({**SAMPLE, **changes})


def test_concurrent_key_creation_and_dataset_import(system):
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert (
            len(set(pool.map(lambda _: local_secret("studio.key"), range(16))))
            == 1
        )

        def insert(_):
            try:
                system.store.import_set(datasets.validate(SAMPLE))
                return True
            except FileExistsError:
                return False

        assert sum(pool.map(insert, range(8))) == 1


def test_rejects_invalid_run_settings(system):
    runner = system.studio.runner
    for limit in (0, -1, 1.1, True, 10000):
        with pytest.raises(ValueError):
            runner.start("gsm8k", limit)
    with pytest.raises(PermissionError):
        runner.start("aider-python", 1)
    for url in (
        "http://example.org/v1",
        "https://name:secret@example.com/v1",
        "http://localhost:0/v1",
        "http://localhost/v1?key=x",
    ):
        with pytest.raises(ValueError):
            Connection(url, system.key)


def test_sandbox_grades_real_suite_and_enforces_timeout():
    if not code_eval.runtime():
        pytest.skip("Requires the macOS code grader")
    good = code_eval.grade(
        "transpose",
        "def transpose(text):\n    rows=text.splitlines()\n    return '\\n'.join(''.join((row.ljust(i+1)[i]) for row in rows[:1+max(j for j,row in enumerate(rows) if len(row)>i)]) for i in range(max(map(len,rows),default=0)))",
    )
    assert good["passed"] and good["ran"] == 12, good
    assert not code_eval.grade("transpose", "def transpose(text): return ''")[
        "passed"
    ]
    with pytest.raises(ValueError):
        code_eval.grade("unknown", "")


def test_evoninfer_state_discovery_and_explicit_settings(tmp_path, monkeypatch):
    from evoninfer import config

    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "EVONINFER_HOME",
        "NANOAGENT_HOME",
        "EVONINFER_API_KEY",
        "NANOATTENTION_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    legacy = tmp_path / ".nanoagent"
    legacy.mkdir(mode=0o700)
    assert config.state_dir() == legacy
    old_key = config.api_key()
    assert config.api_key() == old_key
    new = tmp_path / ".evoninfer"
    new.mkdir(mode=0o700)
    assert config.state_dir() == new
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path / "chosen"))
    monkeypatch.setenv("NANOAGENT_HOME", str(legacy))
    assert config.state_dir() == tmp_path / "chosen"
    monkeypatch.setenv("EVONINFER_API_KEY", "current-test-credential")
    monkeypatch.setenv("NANOATTENTION_API_KEY", "previous-test-credential")
    assert config.api_key() == "current-test-credential"
