"""Exercise setup pricing, snapshot integrity, interrupted jobs and local ownership."""

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_studio import login

from evoninfer import config, model_files, setup, setup_plan, setup_runtime
from evoninfer.connection import Connection
from evoninfer.store import Store

GIB = 1 << 30


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path / "private"))
    root, cache = tmp_path / "library", tmp_path / "external"
    root.mkdir()
    cache.mkdir()
    payload = b"an immutable shard"
    entry = dict(
        path="model.safetensors",
        size=len(payload),
        digest="sha256:" + hashlib.sha256(payload).hexdigest(),
    )
    lock = {
        "MLX Q4": dict(
            repository="publisher/model", revision="ac" * 20, files=[entry]
        ),
        "DFlash2": dict(
            repository="publisher/draft", revision="ab" * 20, files=[entry]
        ),
    }
    monkeypatch.setattr(model_files, "catalog", lambda: lock)
    monkeypatch.setattr(model_files, "locations", lambda name: (root, [cache]))
    return SimpleNamespace(
        folder=root, cache=cache, payload=payload, file=entry
    )


def test_catalog_includes_metadata_and_only_pinned_files():
    lock = model_files.catalog()
    catalog = json.loads((config.DATA / "qwen4-precisions.json").read_text())
    assert len(lock) == len(catalog["variants"]) + 2
    assert {"DFlash2", "GGUF DFlash2"} <= lock.keys()
    for v in catalog["variants"]:
        pack = lock[v["name"]]
        assert (pack["repository"], pack["revision"]) == (
            v["repository"],
            v["revision"],
        )
        assert (
            sum(
                f["size"]
                for f in pack["files"]
                if f["path"].endswith((".gguf", ".safetensors"))
            )
            == v["weight_bytes"]
        )
        assert all(
            ".." not in Path(f["path"]).parts
            and not Path(f["path"]).is_absolute()
            for f in pack["files"]
        )


def test_local_reuse_hashes_without_writing_to_source(library):
    p = library.cache / library.file["path"]
    p.write_bytes(library.payload)
    receipts = {}
    plan = model_files.inventory("MLX Q4", receipts)
    assert plan["directory"] == str(library.cache) and plan["remaining"] == 0
    assert not plan["files"][0]["verified"]
    model_files.prepare(
        plan, receipts, receipts.__setitem__, lambda: None, lambda *a: None
    )
    assert model_files.inventory("MLX Q4", receipts)["files"][0]["verified"]
    p.write_bytes(b"x" * len(library.payload))
    changed = model_files.inventory("MLX Q4", receipts)
    assert not changed["files"][0]["verified"]
    with pytest.raises(ValueError, match="Integrity"):
        model_files.prepare(
            changed,
            receipts,
            receipts.__setitem__,
            lambda: None,
            lambda *a: None,
        )
    assert not list(library.folder.iterdir()) and p.read_bytes().startswith(
        b"x"
    )


def test_resume_download_with_pinned_hash(library, monkeypatch):
    import io

    dest = library.folder / library.file["path"]
    partial = dest.with_name("." + dest.name + ".evoninfer-part")
    partial.write_bytes(library.payload[:5])
    snap = model_files.inventory("MLX Q4", {})
    assert snap["remaining"] == len(library.payload) - 5

    class Response(io.BytesIO):
        status = 206
        headers = {
            "Content-Range": f"bytes 5-{len(library.payload) - 1}/{len(library.payload)}"
        }

    def fetch(req, timeout):
        assert req.get_header("Range") == "bytes=5-"
        return Response(library.payload[5:])

    monkeypatch.setattr(model_files.urllib.request, "urlopen", fetch)
    model_files.prepare(
        snap, {}, lambda *a: None, lambda: None, lambda *a: None
    )
    assert dest.read_bytes() == library.payload and not partial.exists()


@pytest.mark.parametrize("kind", ["hash", "range"])
def test_bad_mirror_never_publishes(library, monkeypatch, kind):
    import io

    class Response(io.BytesIO):
        status = 206 if kind == "range" else 200
        headers = {"Content-Range": "bytes 15-17/18"}

    monkeypatch.setattr(
        model_files.urllib.request,
        "urlopen",
        lambda *a, **kw: Response(b"x" * len(library.payload)),
    )
    with pytest.raises(ValueError):
        model_files.prepare(
            model_files.inventory("MLX Q4", {}),
            {},
            lambda *a: None,
            lambda: None,
            lambda *a: None,
        )
    assert not (library.folder / library.file["path"]).exists()


@pytest.mark.parametrize(
    ("ram", "selected"),
    [
        (24, "GGUF UD-IQ1_S"),
        (32, "MLX Q3 text"),
        (48, "MLX Q4"),
        (64, "MLX Q4"),
        (96, "MLX Q4"),
    ],
)
def test_host_recommendation_and_custom_bounds(
    tmp_path, monkeypatch, ram, selected
):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path / "private"))
    monkeypatch.setattr(
        setup_plan.hardware,
        "identity",
        lambda: dict(
            arch="arm64",
            os="macOS 26.6.2",
            chip="Apple M2 Max",
            gpu_cores=38,
            ram_bytes=ram * GIB,
        ),
    )
    monkeypatch.setattr(
        setup_runtime,
        "installation",
        lambda: dict(available=True, minimum="15.0", dependencies=False),
    )
    facts = setup_plan.overview(Store())
    assert facts["recommended"] == selected
    assert facts["draft_recommended"] == (ram >= 64)
    conn = Connection("http://127.0.0.1:13000/v1", "x" * 16)
    with pytest.raises(ValueError, match="physical memory"):
        setup_plan.review(Store(), conn, dict(total_mib=ram * 1024 + 1), facts)
    c = setup_plan.review(
        Store(),
        conn,
        dict(intent="serve", variant="MLX Q3 text", draft=False),
        facts,
    )
    assert any("kernel" in v for v in c["blocks"])
    d = setup_plan.review(
        Store(),
        conn,
        dict(intent="download", variant="MLX Q3 text", draft=False),
        facts,
    )
    assert not d["blocks"]
    assert d["weights"] < d["download"] and d["budget"] == ram * GIB * 3 // 4


def test_single_job_pause_stale_confirmation_and_restart(library, monkeypatch):
    store = Store()
    conn = Connection("http://127.0.0.1:18767/v1", "z" * 16)
    first, second = setup.Setup(store, conn), setup.Setup(store, conn)
    entered = threading.Event()

    def held(snap, receipts, save, check, report, *, workers, observe=None):
        assert workers == 4
        entered.set()
        for _ in range(100):
            check()
            time.sleep(0.02)
        pytest.fail("The other console could not pause this setup")

    monkeypatch.setattr(model_files, "prepare", held)
    choice = dict(variant="MLX Q4", intent="download", draft=False)
    plan = setup_plan.review(store, conn, choice)
    with pytest.raises(BlockingIOError, match="changed"):
        first.start(dict(choice=choice, token="stale"))
    request = dict(choice=plan["choice"], token=plan["token"])
    job = first.start(request)
    assert entered.wait(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert pool.submit(second.start, request).result()["id"] == job["id"]
    with pytest.raises(BlockingIOError):
        second.start(dict(choice=choice, token="different"))
    second.pause(job["id"])
    first.thread.join(4)
    assert second.status()["state"] == "paused"
    store.set("setup_job", dict(job, state="running"))
    assert second.status()["state"] == "paused"
    first.close()
    second.close()


def test_local_review_stream_and_fresh_receipt(system):
    system.store.set("local_endpoint", system.url)
    with login(system) as c:
        facts = c.get("/api/setup").json()
        assert facts["local"] and len(facts["variants"]) == 13
        plan = c.post("/api/setup/review", json={"intent": "verify"}).json()
        assert plan["download"] == 0 and plan["snapshots"] == []
        bad = c.post(
            "/api/setup/start", json={"choice": plan["choice"], "token": "copy"}
        )
        assert bad.status_code == 409
        started = c.post(
            "/api/setup/start",
            json=dict(choice=plan["choice"], token=plan["token"]),
        )
        assert started.status_code == 200
        system.studio.setup.thread.join(5)
        result = c.get("/api/setup/job").json()["job"]
        assert result["state"] == "ready"
        assert (
            result["result"]["text"] == "42"
            and result["result"]["tool_requests"] == 2
        )
        receipt = result["selfcheck"]
        assert [row["status"] for row in receipt["checks"][-2:]] == [
            "pass",
            "pass",
        ]
        assert "text" not in receipt.get("measurements", {})
        assert system.key not in json.dumps(result)
        system.studio.connection.configure("https://example.org/v1", "r" * 20)
        assert c.get("/api/setup").json() == {"local": False}
        assert (
            c.post(
                "/api/setup/start",
                json={"choice": plan["choice"], "token": plan["token"]},
            ).status_code
            == 403
        )


def test_failed_agent_check_never_marks_ready(system, monkeypatch):
    system.store.set("local_endpoint", system.url)
    monkeypatch.setattr(
        setup_runtime.evaluation,
        "grade_case",
        lambda *a: dict(passed=False, detail="Wrong receipt"),
    )
    s = system.studio.setup
    plan = setup_plan.review(
        system.store, system.studio.connection, {"intent": "verify"}
    )
    s.start(dict(choice=plan["choice"], token=plan["token"]))
    s.thread.join(3)
    assert (
        s.status()["state"] == "failed"
        and "Wrong receipt" in s.status()["detail"]
    )
    receipt = s.status()["selfcheck"]
    assert receipt["status"] == "fail"
    assert receipt["startup_code"] == "EVON-SRV-015"
    assert receipt["incident"] == s.status()["diagnostic"]["incident"]
    checks = {item["name"]: item["status"] for item in receipt["checks"]}
    assert (
        checks["Streaming answer"] == "pass" and checks["Agent tools"] == "fail"
    )
    assert "Wrong receipt" not in json.dumps(receipt)
    assert system.store.setting("setup_last_ready", None) is None


@pytest.mark.parametrize(
    ("draft", "profile"),
    [(False, "default"), (True, "default"), (True, "throughput")],
)
def test_managed_start_applies_options_and_shuts_down_only_owned_api(
    library, monkeypatch, draft, profile
):
    import os
    import socket
    import sys

    from evoninfer import hardware

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    store = Store()
    url = f"http://127.0.0.1:{port}/v1"
    store.set("local_endpoint", url)
    expected_key = "k" * 24
    monkeypatch.setenv("EVONINFER_API_KEY", expected_key)
    conn = Connection(url, expected_key)
    (library.folder / library.file["path"]).write_bytes(library.payload)
    monkeypatch.setattr(
        hardware,
        "identity",
        lambda: dict(
            arch="arm64",
            os="macOS 26.6.2",
            chip="Apple M2 Max",
            gpu_cores=38,
            ram_bytes=96 * GIB,
        ),
    )
    program = """
import argparse, os, signal, sys
from conftest import ContractBackend
from evoninfer import cli, config
from evoninfer.api import create_server
from evoninfer.store import Store
cli._watch_owner("EVONINFER_SETUP_LIFELINE_FD")
parser = argparse.ArgumentParser()
for arg in ("port","context","max-tokens","slots","total-mib"):
    parser.add_argument("--"+arg,type=int)
parser.add_argument("--no-draft",action="store_true")
parser.add_argument("--agent-profile", default="default")
a = parser.parse_args(sys.argv[2:])
assert a.slots == 2 and a.context == 2048
assert a.agent_profile == os.environ["EXPECTED_PROFILE"]
if not a.no_draft:
    assert os.path.isfile(os.path.join(os.environ["NANO_DRAFT_DIR"],"model.safetensors"))
assert os.path.isfile(os.path.join(os.environ["NANO_TARGET_DIR"],"model.safetensors"))
b = ContractBackend()
b.profile = dict(dflash=not a.no_draft,slots=a.slots,context=a.context)
cli._serve(create_server(a.port,b,config.api_key(),Store()))
"""
    info = dict(
        available=True,
        minimum="15.0",
        dependencies=False,
        command=[sys.executable, "-c", program],
        env={
            "EXPECTED_PROFILE": profile,
            "PYTHONPATH": os.pathsep.join(
                [
                    str(Path(__file__).resolve().parent),
                    str(Path(config.__file__).resolve().parents[1]),
                ]
            ),
        },
    )
    monkeypatch.setattr(setup_runtime, "installation", lambda: info)
    service = setup.Setup(store, conn)
    plan = setup_plan.review(
        store,
        conn,
        dict(
            intent="serve",
            variant="MLX Q4",
            draft=draft,
            agent_profile=profile,
            context=2048,
            slots=2,
            kernel="standard",
        ),
    )
    assert not plan["blocks"]
    assert plan["experimental"] == (not draft)
    req = dict(choice=plan["choice"], token=plan["token"])
    if plan["experimental"]:
        with pytest.raises(ValueError, match="acknowledgment"):
            service.start(req)
    try:
        service.start(dict(req, accept_trial=plan["experimental"]))
        service.thread.join(45)
        job = service.status()
        assert job["state"] == "ready", job
        assert job["result"]["profile"] == dict(
            dflash=draft, slots=2, context=2048
        )
        saved = store.setting("setup_last_ready")["choice"]
        assert saved["agent_profile"] == profile and saved["draft"] is draft
        args = service.launch_spec["args"]
        assert ("--agent-profile" in args) == (profile == "throughput")
        assert ("--no-draft" in args) == (not draft)
        assert service.process.poll() is None
    finally:
        service.close()
    assert service.process.poll() is not None
    assert not setup_runtime.occupied(port)


def test_mirror_range_fallback_requires_new_cost_review(library, monkeypatch):
    import io

    class Response(io.BytesIO):
        status = 200
        headers = {}

    dest = library.folder / library.file["path"]
    partial = dest.with_name("." + dest.name + ".evoninfer-part")
    partial.write_bytes(library.payload[:5])
    monkeypatch.setattr(
        model_files.urllib.request,
        "urlopen",
        lambda *a, **kw: Response(library.payload),
    )
    first = model_files.inventory("MLX Q4", {})
    assert first["remaining"] == len(library.payload) - 5
    with pytest.raises(ValueError, match="revised download size"):
        model_files.prepare(
            first, {}, lambda *a: None, lambda: None, lambda *a: None
        )
    assert partial.read_bytes() == library.payload[:5] and not dest.exists()
    revised = model_files.inventory("MLX Q4", {})
    assert revised["remaining"] == len(library.payload)
    model_files.prepare(
        revised, {}, lambda *a: None, lambda: None, lambda *a: None
    )
    assert dest.read_bytes() == library.payload


def test_rejected_source_recovers_into_separate_snapshot(library, monkeypatch):
    import io

    class Response(io.BytesIO):
        status = 200
        headers = {}

    original = library.cache / library.file["path"]
    original.write_bytes(b"x" * len(library.payload))
    receipts = {}
    with pytest.raises(ValueError, match="Integrity"):
        model_files.prepare(
            model_files.inventory("MLX Q4", receipts),
            receipts,
            receipts.__setitem__,
            lambda: None,
            lambda *a: None,
        )
    fresh = model_files.inventory("MLX Q4", receipts)
    assert fresh["remaining"] == len(library.payload) and fresh[
        "directory"
    ] != str(library.cache)
    monkeypatch.setattr(
        model_files.urllib.request,
        "urlopen",
        lambda *a, **kw: Response(library.payload),
    )
    directory = model_files.prepare(
        fresh, receipts, receipts.__setitem__, lambda: None, lambda *a: None
    )
    assert (directory / library.file["path"]).read_bytes() == library.payload
    assert original.read_bytes() == b"x" * len(library.payload)
    assert model_files.inventory("MLX Q4", receipts)["remaining"] == 0


def test_stale_archive_is_not_selectable(tmp_path, monkeypatch):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("EVONINFER_BUILD", str(tmp_path))
    monkeypatch.setenv(
        "EVONINFER_QWEN4_M2MAX_BUNDLE", str(tmp_path / "archive")
    )
    monkeypatch.setattr(setup_runtime.hardware, "os_build", lambda: "TEST")
    archive = tmp_path / "archive"
    archive.mkdir()
    packed = archive / "pipelines.metallib"
    packed.write_bytes(b"test")
    manifest = dict(
        format=1,
        weights="embedded",
        profile="qwen4-35b-a3b-dflash2-m2max-38",
        os_build="TEST",
        target_revision=config.MODEL_FILES["target"][1],
        draft_revision=config.MODEL_FILES["draft"][1],
        archive_sha256=hashlib.sha256(b"test").hexdigest(),
        pipeline_count=1,
    )
    (archive / "manifest.json").write_text(json.dumps(manifest))
    assert setup_runtime.kernel_profiles(False) == {}
    assert (
        setup_runtime.kernel_profiles(True)["embedded"]["digest"]
        == manifest["archive_sha256"]
    )
    packed.write_bytes(b"changed")
    assert setup_runtime.kernel_profiles(True) == {}


def test_user_selected_library_and_source_preserve_original(library, tmp_path):
    external = tmp_path / "external install"
    external.mkdir()
    source = tmp_path / "existing model"
    source.mkdir()
    original = source / library.file["path"]
    original.write_bytes(library.payload)
    snap = model_files.inventory(
        "MLX Q4", {}, library=external, source_folder=source
    )
    assert snap["remaining"] == 0 and snap["disk_bytes"] == len(library.payload)
    assert snap["files"][0]["copy"] and not list(external.iterdir())
    dest = model_files.prepare(
        snap, {}, lambda *a: None, lambda: None, lambda *a: None
    )
    assert dest.is_relative_to(external / "evoninfer-models")
    assert (dest / library.file["path"]).read_bytes() == original.read_bytes()
    assert (
        model_files.inventory(
            "MLX Q4", {}, library=external, source_folder=source
        )["disk_bytes"]
        == 0
    )
    with pytest.raises(ValueError):
        model_files.directory("relative/path")


def test_expired_volume_and_replayed_confirmation(library, monkeypatch):
    import os

    store = Store()
    conn = Connection("http://127.0.0.1:18767/v1", "v" * 16)
    (library.cache / library.file["path"]).write_bytes(library.payload)
    snap = model_files.inventory("MLX Q4", {})
    snap["volume"] += 1
    with pytest.raises(ValueError, match="disk changed"):
        model_files.prepare(
            snap, {}, lambda *a: None, lambda: None, lambda *a: None
        )
    engine = setup.Setup(store, conn)
    plan = setup_plan.review(
        store, conn, {"variant": "MLX Q4", "intent": "download", "draft": False}
    )
    req = dict(
        choice=plan["choice"],
        token=plan["token"],
        confirmation=os.urandom(16).hex(),
    )
    first = engine.start(req)
    engine.thread.join(3)
    assert engine.status()["state"] == "ready"
    assert engine.start(req)["id"] == first["id"]
    with pytest.raises(BlockingIOError):
        engine.start(dict(req, token="different"))
    engine.close()


def test_frozen_runtime_uses_only_the_paired_offline_interpreter(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(setup_runtime.sys, "frozen", True, raising=False)
    monkeypatch.setattr(setup_runtime.sys, "executable", str(tmp_path / "host"))
    python = tmp_path / "local-engine/python/bin/python3.12"
    python.parent.mkdir(parents=True)
    assert setup_runtime.installation()["command"] == []
    python.touch(mode=0o755)
    info = setup_runtime.installation()
    assert info["command"] == [str(python), "-I", "-B", "-m", "evoninfer"]
    assert info["env"] == {
        "EVONINFER_BUILD": str(tmp_path / "local-engine/libexec")
    }
    assert not info["dependencies"]


def test_start_saved_requires_verified_local_weights(library, monkeypatch):
    store = Store()
    engine = setup.Setup(
        store,
        Connection("http://127.0.0.1:18767/v1", "local-test-key-for-start"),
    )
    review = engine.start_saved()
    assert (
        review["review_required"]
        and review["diagnostic"]["code"] == "EVON-SRV-001"
    )
    store.set(
        "setup_last_ready", {"choice": {"intent": "serve", "variant": "MLX Q4"}}
    )
    plan = {
        "download": 42,
        "blocks": [],
        "experimental": False,
        "token": "frozen",
        "choice": {"intent": "serve"},
    }
    monkeypatch.setattr(setup_plan, "review", lambda *a: plan)
    monkeypatch.setattr(
        setup_runtime, "installation", lambda: {"dependencies": False}
    )
    review = engine.start_saved()
    assert (
        review["review_required"]
        and review["diagnostic"]["code"] == "EVON-SRV-002"
    )
    plan["download"] = 0
    monkeypatch.setattr(engine, "start", lambda value: value)
    assert engine.start_saved() == {"choice": plan["choice"], "token": "frozen"}
    monkeypatch.setattr(engine, "local", lambda: False)
    with pytest.raises(PermissionError):
        engine.start_saved()
