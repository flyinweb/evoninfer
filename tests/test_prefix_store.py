"""Verify the private IQ1_S checkpoint namespace and fail-closed admission."""

import copy
import os
import time

import pytest

from evoninfer import paged_model
from evoninfer.engine import gguf
from evoninfer.engine.prefix_store import MAX_AGE, PrefixStore


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path / "state"))
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"executable")
    binary.chmod(0o700)
    binary.with_name("evon-prefill-v1").touch()
    shards = [tmp_path / f"Q-{i:05}-of-00002.gguf" for i in (1, 2)]
    for shard in shards:
        shard.write_bytes(b"weights")
    reader = paged_model.Reader(paged_model.VARIANT, True, 64, 512)
    return PrefixStore(binary, shards[0], 16384, reader, 32, False)


def request():
    return dict(
        user="evon",
        prompt_cache_key="project",
        evon_agent_anchor=True,
        messages=[
            dict(role="system", content="rules"),
            dict(role="user", content="one"),
        ],
        tools=[dict(name="read")],
        chat_template_kwargs={"enable_thinking": False},
    )


def cache_key(store, body, owner="one"):
    return store.key(gguf.prefix_scope(body, owner), body)


def test_static_prefix_only(checkpoint):
    original = request()
    key = cache_key(checkpoint, original)
    assert key and cache_key(checkpoint, original, "two") != key
    for field, value in (
        ("user", "another"),
        ("prompt_cache_key", "other"),
        ("tools", [dict(name="write")]),
        ("tool_choice", "none"),
        ("chat_template_kwargs", {"enable_thinking": True}),
        ("response_format", {"type": "json_object"}),
    ):
        assert cache_key(checkpoint, dict(original, **{field: value})) != key
    body = copy.deepcopy(original)
    body["messages"][1]["content"] = "two"
    assert cache_key(checkpoint, body) == key
    body["messages"][0]["content"] = "other rules"
    assert cache_key(checkpoint, body) != key
    body["messages"].append(dict(role="assistant", content="reply"))
    assert cache_key(checkpoint, body) is None
    del original["prompt_cache_key"]
    assert cache_key(checkpoint, original) is None


def test_guard_changed_shard(checkpoint):
    key = cache_key(checkpoint, request())
    assert key
    checkpoint.inputs[-1].write_bytes(b"changed")
    assert cache_key(checkpoint, request()) is None


def test_authenticate_before_slot_restore(checkpoint, tmp_path):
    source = tmp_path / "prefix.bin"
    stage = tmp_path / "restore.bin"
    key = cache_key(checkpoint, request())
    source.write_bytes(b"sequence")
    assert checkpoint.save(key, source) == 8
    assert not source.exists()
    assert checkpoint.stage("b" * 64, stage) is None
    path = checkpoint.stage(key, stage)
    assert path.samefile(stage) and stage.read_bytes() == b"sequence"
    assert path.stat().st_mode & 0o077 == 0
    stage.unlink()
    path.write_bytes(b"tampered")
    assert checkpoint.stage(key, stage) is None
    assert not path.exists() and not stage.exists()


def test_expire_and_evict(checkpoint, tmp_path):
    source = tmp_path / "prefix.bin"
    source.write_bytes(bytes(33))
    assert checkpoint.save("a" * 64, source) == 0
    for i in range(2):
        source.write_bytes(bytes(20))
        assert checkpoint.save(str(i) * 64, source) == 20
    (path,) = checkpoint.root.glob("*.state")
    assert path.name.startswith("1" * 64)
    past = time.time() - MAX_AGE - 1
    os.utime(path, (past, past))
    checkpoint.trim()
    assert not list(checkpoint.root.glob("*.state"))


def test_untrusted_root_falls_back_to_cold(checkpoint):
    binary, model, _ = checkpoint.inputs
    profile = dict(
        context=16384, slots=1, max_tokens=4096, effort="off", disk_mib=1
    )
    reader = paged_model.Reader(
        paged_model.VARIANT, True, 64, 512, physical_bytes=16 << 30
    )
    checkpoint.root.chmod(0o755)
    backend = gguf.GgufBackend(binary, model, profile, 12 << 30, reader)
    assert backend.store is None and backend.prefix_stats["failures"] == 1
    profile["disk_mib"] = 0
    backend = gguf.GgufBackend(binary, model, profile, 12 << 30, reader)
    assert backend.store is None and backend.prefix_stats["failures"] == 0


def test_reject_symlink(checkpoint, tmp_path):
    outsider = tmp_path / "private"
    outsider.write_bytes(b"unchanged")
    (checkpoint.root / "a.state").symlink_to(outsider)
    with pytest.raises(ValueError, match="private"):
        checkpoint.trim()
    assert outsider.read_bytes() == b"unchanged"


def test_synthetic_prime_rejects_transcripts_and_never_invokes_tools(
    monkeypatch,
):
    from pathlib import Path
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    from prime_agent_prefix import prime, prime_request

    template = request()
    template.pop("evon_agent_anchor")
    template.pop("chat_template_kwargs")
    with pytest.raises(ValueError, match="system"):
        prime_request(template)
    template["messages"].pop()
    with pytest.raises(ValueError, match="extra"):
        prime_request(dict(template, stream=True))
    client = Mock()
    stats = dict(enabled=True, writes=0, reads=0, failures=0)
    client.request.side_effect = [
        {"agent_prefix": stats},
        {
            "usage": {"prompt_tokens": 700},
            "choices": [{"message": {"tool_calls": [{}]}}],
        },
        {"agent_prefix": dict(stats, writes=1)},
    ]
    assert prime(client, template)["writes"] == 1
    assert client.request.call_count == 3
    assert len(template["messages"]) == 1
    assert (
        client.request.call_args_list[1].args[2]["messages"][-1]["role"]
        == "user"
    )


def test_gateway_namespace_requires_opt_in_and_a_local_workspace(tmp_path):
    pytest.importorskip("aiohttp")
    from evoninfer.bot_gateway import BotGateway
    from evoninfer.config import MODEL
    from evoninfer.connection import Connection

    def namespace(folder, key="A" * 40, url="http://127.0.0.1:18767/v1"):
        gateway = BotGateway(
            Connection(url, key), MODEL, prefix_workspace=folder
        )
        try:
            return gateway.prompt_cache_key
        finally:
            gateway.loop.close()

    assert namespace(None) != namespace(None)
    key = namespace(tmp_path)
    assert namespace(tmp_path) == key
    assert namespace(tmp_path.parent) != key
    assert namespace(tmp_path, "B" * 40) != key
    remote = "https://example.org/v1"
    assert namespace(tmp_path, url=remote) != namespace(tmp_path, url=remote)


def test_advice_never_fetches_sparse_tables_or_ignores_pressure(
    tmp_path, monkeypatch
):
    import fcntl
    import struct
    import sys

    from evoninfer import memory

    model = tmp_path / "model-00001-of-00002.gguf"
    model.write_bytes(b"short")
    monkeypatch.setattr(sys, "platform", "darwin")
    hints = []
    monkeypatch.setattr(
        fcntl,
        "fcntl",
        lambda fd, cmd, payload: hints.append(
            (cmd, *struct.unpack("@qi4x", payload))
        ),
    )
    assert not gguf.advise_first_shard(model)
    assert not gguf.advise_first_shard(
        model.with_name("model-00002-of-00002.gguf")
    )
    from types import SimpleNamespace

    monkeypatch.setattr(
        os, "fstat", lambda _: SimpleNamespace(st_size=9752076384)
    )
    levels = iter((1, 1, 2))
    monkeypatch.setattr(memory, "pressure", lambda: next(levels))
    assert gguf.advise_first_shard(model) == 256 << 20
    assert hints == [(44, 0, 128 << 20), (44, 128 << 20, 128 << 20)]
    monkeypatch.setattr(memory, "pressure", lambda: 1)
    hints.clear()
    assert gguf.advise_first_shard(model) == 3 << 30
    assert len(hints) == 24
    assert hints[-1][1] + hints[-1][2] == 3 << 30


def test_restart_state_namespace_covers_kernel_options(checkpoint):
    binary, model, _ = checkpoint.inputs
    reader = paged_model.Reader(paged_model.VARIANT, True, 64, 512)
    keys = {
        cache_key(
            PrefixStore(binary, model, 16384, reader, 32, gate, tail, compact),
            request(),
        )
        for gate, tail, compact in [
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (False, True, True),
        ]
    }
    assert len(keys) == 4


def test_capability_marker_and_compact_dependencies(checkpoint):
    binary, model, _ = checkpoint.inputs
    reader = paged_model.Reader(paged_model.VARIANT, True, 64, 512)
    profile = dict(
        context=16384, slots=1, max_tokens=4096, effort="off", disk_mib=512
    )

    def trial(joined=False, fused=False):
        study = paged_model.Prefill(True, joined, True, fused)
        return gguf.GgufBackend(
            binary, model, profile, 12 << 30, reader, study=study
        )

    with pytest.raises(ValueError, match="compact-capable"):
        trial()
    binary.with_name("evon-compact-v1").touch()
    with pytest.raises(ValueError, match="joined tails"):
        trial()
    backend = trial(joined=True)
    assert backend.compact and backend.store is not None
    with pytest.raises(ValueError, match="original gate"):
        trial(joined=True, fused=True)


@pytest.mark.parametrize("pressure", [None, 0, 2, 4])
@pytest.mark.parametrize("approved", [[1024], [2048], [1024, 2048]])
def test_calibrated_checkpoint_tracks_child_mask(
    checkpoint, tmp_path, monkeypatch, pressure, approved
):
    """A fallback child must never read or overwrite a matrix checkpoint."""
    from types import SimpleNamespace

    from evoninfer.engine import metal_route as route

    host = dict(
        chip="Apple M2 Max",
        gpu_cores=38,
        ram_bytes=16 << 30,
        arch="arm64",
        os="macOS 26",
    )
    binary = checkpoint.inputs[0]
    (binary.parent / route.MARKER).touch()
    reader = paged_model.Reader(
        paged_model.VARIANT,
        True,
        64,
        2048,
        physical_bytes=16 << 30,
        prefill=paged_model.COLD_MODE,
    )
    store = PrefixStore(
        binary, checkpoint.inputs[-2], 32768, reader, 256, True, True, True
    )
    backend = SimpleNamespace(
        reader=reader, binary=binary, profile={}, store=store
    )
    monkeypatch.setattr(
        route, "calibrate", lambda *a, **kw: dict(rows=approved.copy())
    )
    route.configure(backend, host, 12 << 30)
    args = gguf.worker_command(binary, checkpoint.inputs[-2], "socket", 32768)
    body = request()
    source = tmp_path / "prefix.bin"
    stage = tmp_path / "restore.bin"

    def launch(level, rows):
        monkeypatch.setattr(route.memory, "pressure", lambda: level)
        command = backend.reader.configure(args)
        assert command[2] == "EVON_MMA_ROWS=" + ",".join(map(str, rows))
        assert backend.profile["metal_calibration"]["rows"] == approved
        assert backend.profile["metal_launch_rows"] == rows
        assert store.profile[-4] == "adaptive-mma-v2"
        key = cache_key(store, body)
        assert key
        return key

    matrix = launch(1, approved)
    store.profile[-4] = "adaptive-mma-v1"
    assert cache_key(store, body) != matrix
    store.profile[-4] = route.CACHE_NAMESPACE
    source.write_bytes(b"matrix checkpoint")
    assert store.save(matrix, source)
    fallback = launch(pressure, [])
    assert fallback != matrix
    assert store.stage(fallback, stage) is None
    source.write_bytes(b"vector checkpoint")
    assert store.save(fallback, source)
    # Pressure can change mid-request. Only a new child changes the binding.
    monkeypatch.setattr(route.memory, "pressure", lambda: 1)
    assert cache_key(store, body) == fallback
    assert launch(1, approved) == matrix
    assert (
        store.stage(matrix, stage)
        and stage.read_bytes() == b"matrix checkpoint"
    )
    stage.unlink()
    assert launch(pressure, []) == fallback
    assert (
        store.stage(fallback, stage)
        and stage.read_bytes() == b"vector checkpoint"
    )
