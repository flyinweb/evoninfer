"""AX-04/08. A valid import does not authorize different bytes at reader startup."""

import fcntl
import hashlib
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evoninfer import frozen_import as installer
from evoninfer import frozen_pack as pack
from evoninfer import frozen_reader as reader


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "model"
    path.mkdir(mode=0o700)
    for name, key, data in [
        (pack.FIRST, "EXPERT", b"first"),
        (pack.SECOND, "NGRAM", b"second"),
    ]:
        monkeypatch.setattr(
            pack, key, (len(data), hashlib.sha256(data).hexdigest())
        )
        (path / name).write_bytes(data)
    (path / installer.MARKER).write_bytes(installer._manifest(path.name))
    return path


@pytest.fixture
def factory(monkeypatch, model):
    identities = {
        (f.stat().st_dev, f.stat().st_ino)
        for f in model.iterdir()
        if f.name != installer.MARKER
    }
    monkeypatch.setattr(reader, "_mapped", Mock(return_value=identities))
    worker = SimpleNamespace(
        process=SimpleNamespace(pid=1234, poll=Mock(return_value=None)),
        ready=Mock(),
        close=Mock(),
    )
    return Mock(return_value=worker)


def test_admit_both_verified_mappings(model, factory):
    worker = reader.start(model, factory)
    factory.assert_called_once_with(model / pack.FIRST)
    worker.ready.assert_called_once()
    worker.close.assert_not_called()
    reader._mapped.assert_called_once_with(1234)


@pytest.mark.parametrize("name", [installer.MARKER, pack.FIRST, pack.SECOND])
@pytest.mark.parametrize(
    "damage", ["same_size", "symlink", "hardlink", "missing", "fifo"]
)
def test_reject_substitution_before_start(model, factory, name, damage):
    shard = model / name
    old = model.parent / "old"
    shard.rename(old)
    if damage == "same_size":
        shard.write_bytes(b"x" * old.stat().st_size)
    elif damage == "symlink":
        shard.symlink_to(old)
    elif damage == "hardlink":
        shard.hardlink_to(old)
    elif damage == "fifo":
        os.mkfifo(shard)
    with pytest.raises((ValueError, OSError)):
        reader.start(model, factory)
    factory.assert_not_called()
    assert old.is_file()


@pytest.mark.parametrize(
    "damage",
    [
        "manifest",
        "directory",
        "write",
        "replace",
        "extra",
        "mapping",
        "timeout",
        "death",
        "unready",
    ],
)
def test_failed_private_reader_closes_without_deleting_import(
    model, factory, damage
):
    worker = factory.return_value

    def change():
        if damage == "manifest":
            (model / installer.MARKER).write_bytes(b"changed")
        elif damage == "directory":
            model.rename(model.parent / "original")
            model.mkdir(mode=0o700)
        elif damage == "write":
            (model / pack.SECOND).write_bytes(b"SECOND")
        elif damage == "replace":
            new = model.parent / "replacement"
            new.write_bytes((model / pack.FIRST).read_bytes())
            new.replace(model / pack.FIRST)
        elif damage == "extra":
            (model / "extra").touch()
        elif damage == "mapping":
            reader._mapped.return_value.pop()
        elif damage == "timeout":
            reader._mapped.side_effect = subprocess.TimeoutExpired("lsof", 5)
        elif damage == "death":
            worker.process.poll.side_effect = [None, 1]
        elif damage == "unready":
            raise OSError("health failed")

    worker.ready.side_effect = change
    with pytest.raises((OSError, subprocess.TimeoutExpired)):
        reader.start(model, factory)
    worker.close.assert_called_once()
    assert model.exists()
    with installer._directory(model.parent) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_no_start_during_install(model, factory):
    with installer._directory(model.parent) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            reader.start(model, factory)
    factory.assert_not_called()


def test_mapping_query_is_scoped_and_ignores_open_descriptors(monkeypatch):
    run = Mock(
        return_value=SimpleNamespace(
            stdout=b"p23\0\nftxt\0tREG\0D0x1000010\0i40\0\nf4\0tREG\0D0x1000010\0i41\0\n"
        )
    )
    monkeypatch.setattr(subprocess, "run", run)
    assert reader._mapped(23) == {(0x1000010, 40)}
    argv = run.call_args.args[0]
    assert argv[:1] == ["/usr/sbin/lsof"] and argv[3:7] == [
        "-p",
        "23",
        "-d",
        "txt",
    ]
    assert (
        run.call_args.kwargs["timeout"] == 5 and run.call_args.kwargs["check"]
    )
    with pytest.raises(ValueError):
        reader._mapped(24)


@pytest.mark.skipif(
    sys.platform != "darwin", reason="Uses macOS mapped-file reporting."
)
@pytest.mark.parametrize("both", [False, True])
def test_mac_private_child_must_map_both_shards(model, both):
    child = None

    def create(first):
        nonlocal child
        args = [first, model / pack.SECOND] if both else [first]
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import mmap,sys; "
                "files=[open(p,'rb') for p in sys.argv[1:]]; "
                "maps=[mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) for f in files]; "
                "print('ready',flush=True);sys.stdin.read()",
                *args,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

        def ready():
            assert child.stdout.readline() == b"ready\n"

        def close():
            child.stdin.close()
            child.wait(timeout=5)
            child.stdout.close()

        return SimpleNamespace(process=child, ready=ready, close=close)

    try:
        if both:
            worker = reader.start(model, create)
            assert worker.process.poll() is None
            worker.close()
        else:
            with pytest.raises(OSError, match="map both"):
                reader.start(model, create)
        assert child.returncode == 0
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()


def test_offline_admission_receipt(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import qualify_frozen_reader as proof

    folder = proof.ROOT / "docs/performance/experiments/mac16-frozen-reader"
    attempt = folder / "attempts/20261220T044735Z-6f50dc0f"
    assert proof.audit(attempt) == proof.load(folder / "audit.json")
    for arm, key, value in [
        (0, "spawned", True),
        (1, "mapped_original_table", True),
        (1, "reaped", False),
        (1, "socket_removed", False),
        (2, "admitted", False),
        (2, "pressure", 4),
    ]:
        data = proof.load(attempt / "cases.json")
        data["rows"][arm][key] = value
        with pytest.raises(ValueError):
            proof.grade(data)
