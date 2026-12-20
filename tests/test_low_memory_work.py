"""Regression checks for a 16 GB Mac and ordinary Work site permissions."""

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from evoninfer import (
    paged_model,
    setup_plan,
    setup_runtime,
    telemetry,
    work_access,
)
from evoninfer.connection import Connection
from evoninfer.engine import gguf
from evoninfer.store import Store


def test_mac_permission_operations_are_fixed_and_do_not_expose_metadata(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(work_access, "_computer_helper", lambda: "/helper")

    def run(command, **kwargs):
        assert command == ["/helper"]
        rpc = json.loads(kwargs["input"])
        calls.append((rpc["method"], rpc["params"]))
        state = dict(
            platform="darwin",
            accessibility=True,
            screenRecording=False,
            helper="/private",
            opened=True,
        )
        return SimpleNamespace(
            stdout=json.dumps(dict(id=rpc["id"], result=state))
        )

    monkeypatch.setattr(work_access.subprocess, "run", run)
    assert work_access.mac_permission("status") == dict(
        accessibility=True, screen=False
    )
    assert calls == [("permissionStatus", {})]
    assert not work_access.mac_permission("request", "screen")["screen"]
    assert calls[-1] == ("requestPermission", {"permission": "screenRecording"})
    assert work_access.mac_permission("settings", "accessibility") == {
        "opened": True
    }
    assert calls[-1][0] == "openPermissionSettings"
    for action, pane in [
        ("screenshot", "screen"),
        ("status", "screen"),
        ("request", "camera"),
        ("request", None),
        ("request", []),
    ]:
        with pytest.raises(ValueError):
            work_access.mac_permission(action, pane)
    assert len(calls) == 3


def test_mac_permission_rejects_untrusted_response(monkeypatch):
    monkeypatch.setattr(work_access, "_computer_helper", lambda: "/helper")
    monkeypatch.setattr(
        work_access.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout='{"id":"wrong","result":{"opened":true}}'
        ),
    )
    with pytest.raises(ValueError, match="did not respond"):
        work_access.mac_permission("settings", "screen")


def test_16gb_mac_prices_unified_memory_separately_from_model_storage(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path))
    monkeypatch.setattr(
        setup_plan.hardware,
        "identity",
        lambda: dict(
            arch="arm64",
            os="macOS 26.6.2",
            chip="Apple M1",
            gpu_cores=8,
            ram_bytes=16 << 30,
        ),
    )
    monkeypatch.setattr(
        setup_runtime,
        "installation",
        lambda: dict(
            available=True,
            gguf_available=True,
            minimum="15.0",
            dependencies=False,
        ),
    )
    monkeypatch.setattr(setup_runtime, "occupied", lambda _: False)
    monkeypatch.setattr(setup_plan.memory, "pressure", lambda: 1)
    store = Store()
    facts = setup_plan.overview(store)
    conn = Connection("http://127.0.0.1:18767/v1", "x" * 32)
    assert facts["recommended"] == paged_model.VARIANT
    assert facts["budget_bytes"] == 12 << 30
    plan = setup_plan.review(store, conn, {}, facts)
    assert (
        not plan["blocks"]
        and plan["choice"]["intent"] == "serve"
        and plan["paged"]
    )
    assert plan["weights"] > 19 << 30
    assert plan["budget"] == 12 << 30 and not plan["choice"]["draft"]
    assert plan["choice"]["slots"] == 1 and plan["choice"]["context"] <= 16384
    for extra in (
        {"total_mib": 11264},
        {"total_mib": 16384},
        {"slots": 2},
        {"context": 32768},
    ):
        blocked = setup_plan.review(
            store, conn, dict(intent="serve", **extra), facts
        )
        assert (
            blocked["blocks"]
            and blocked["download_available"]
            and not blocked["experimental"]
        )
        download = setup_plan.review(
            store, conn, dict(intent="download", **extra), facts
        )
        assert not download["blocks"]
    absent = setup_plan.review(
        store,
        conn,
        dict(intent="serve", variant=paged_model.VARIANT),
        dict(facts, paged=False),
    )
    assert absent["blocks"] and not absent["paged"]


def test_gguf_stream_preserves_function_arguments_usage_and_completion():
    def chunk(choice, **extra):
        value = dict(
            id="a", created=42, choices=[choice] if choice else [], **extra
        )
        return b"data: " + json.dumps(value).encode() + b"\n\n"

    begin = {
        "index": 0,
        "id": "call",
        "function": {"name": "read", "arguments": '{"file"'},
    }
    rest = {"index": 0, "function": {"arguments": ':"sample"}'}}
    response = io.BytesIO(
        chunk({"delta": {"tool_calls": [begin]}})
        + chunk(
            {"delta": {"tool_calls": [rest]}, "finish_reason": "tool_calls"}
        )
        + chunk(
            None,
            usage={
                "prompt_tokens": 4,
                "completion_tokens": 5,
                "total_tokens": 9,
            },
        )
        + b"data: [DONE]\n\n"
    )
    result = gguf.collect(response, None)
    (call,) = result["choices"][0]["message"]["tool_calls"]
    assert call == {
        "type": "function",
        "id": "call",
        "function": {"name": "read", "arguments": '{"file":"sample"}'},
    }
    assert result["usage"]["total_tokens"] == 9
    with pytest.raises(ValueError, match="before the generation finished"):
        gguf.collect(io.BytesIO(chunk({"delta": {"content": "partial"}})), None)


@pytest.mark.parametrize(
    "prompt,details,reused",
    [
        (2306, {"cached_tokens": 2053}, 2053),
        (2306, {"cached_tokens": 0}, 0),
        (3, {"cached_tokens": 3}, 3),
        (3, {}, None),
        (3, None, None),
        (3, {"cached_tokens": -1}, None),
        (3, {"cached_tokens": 4}, None),
        (3, {"cached_tokens": True}, None),
        (3, {"cached_tokens": "1"}, None),
        (3.0, {"cached_tokens": 1}, None),
    ],
)
def test_gguf_trace_counts_only_reported_prompt_reuse(prompt, details, reused):
    usage = dict(prompt_tokens=prompt, prompt_tokens_details=details)
    event = dict(
        id="a",
        created=42,
        choices=[
            dict(delta={"content": "private answer"}, finish_reason="stop")
        ],
        usage=usage,
    )
    stream = io.BytesIO(
        b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n"
    )
    result = gguf.collect(stream, None)
    assert result["usage"] == usage
    trace = telemetry.Measurement("chat")
    trace.attach(result)
    native = trace.data["native"]
    assert "private answer" not in str(trace.data)
    if reused is None:
        assert "reused_prefix_tokens" not in native
        assert "new_prefill_tokens" not in native
    else:
        assert native["reused_prefix_tokens"] == reused
        assert native["new_prefill_tokens"] == prompt - reused


def test_site_grants_are_exact_revocable_and_concurrent(tmp_path):
    path = tmp_path / "allowed-sites.json"
    assert work_access.read(path)["sites"] == []
    assert work_access.read(path)["mode"] == "all"
    with pytest.raises(ValueError):
        work_access.edit(path, "mode", "allow-some")
    path.write_text(
        json.dumps(dict(revision="legacy", sites=["https://one.test"]))
    )
    assert work_access.read(path)["mode"] == "ask"
    assert work_access.edit(path, "mode", "all")["mode"] == "all"
    assert work_access.edit(path, "mode", "ask")["sites"] == [
        "https://one.test"
    ]
    assert work_access.origin("ExAmple.com:443/") == "https://example.com"
    assert work_access.origin("http://[::1]:5000") == "http://[::1]:5000"
    for bad in (
        "https://*.example.org",
        "https://user@example.org",
        "file:///tmp",
        "https://example.com/private",
        "https://foo.test?query",
        "https://127.1",
        "https://x:0",
    ):
        with pytest.raises(ValueError):
            work_access.origin(bad)
    barrier = threading.Barrier(3)

    def add(site):
        barrier.wait()
        work_access.edit(path, "add", site)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(add, ["one.test", "two.test", "three.test"]))
    before = work_access.read(path)
    assert len(before["sites"]) == 3
    result = work_access.edit(path, "remove", "two.test")
    assert result["revision"] != before["revision"] and result["sites"] == [
        "https://one.test",
        "https://three.test",
    ]


def test_verified_setup_survives_restart_until_owner_changes_settings(
    tmp_path, monkeypatch
):
    from evoninfer import preferences, setup

    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path))
    store = Store()
    conn = Connection("http://127.0.0.1:18767/v1", "x" * 32)
    manager = setup.Setup(store, conn)
    choice = dict(
        intent="serve",
        variant=paged_model.VARIANT,
        context=16_384,
        slots=1,
        total_mib=0,
    )
    store.set(
        "setup_last_ready",
        dict(choice=choice, settings_revision=0, launch_fingerprint="verified"),
    )
    saved = preferences.read(store)
    assert saved["profile"]["slots"] == 1
    assert saved["profile"]["context"] == 16384
    plan = dict(
        choice=choice,
        launch_fingerprint="verified",
        experimental=True,
        download=0,
        blocks=[],
        token="current",
    )
    monkeypatch.setattr(
        manager.background, "status", lambda: {"enabled": False}
    )
    monkeypatch.setattr(
        setup_runtime, "installation", lambda: {"dependencies": False}
    )
    monkeypatch.setattr(
        setup_plan, "review", lambda store, conn, supplied: plan
    )
    monkeypatch.setattr(manager, "start", lambda request: request)
    assert manager.start_saved()["accept_trial"] is True
    preferences.save(
        store, dict(revision=0, profile=saved["profile"] | {"context": 8192})
    )
    assert preferences.read(store)["profile"]["context"] == 8192
    plan["launch_fingerprint"] = "different"
    review = manager.start_saved()
    assert (
        review["review_required"]
        and review["diagnostic"]["code"] == "EVON-SRV-003"
    )
