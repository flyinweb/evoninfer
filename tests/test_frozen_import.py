"""AX-04/08. Exercise interrupted IQ1 imports without real model weights."""

import errno
import hashlib
import os
from types import SimpleNamespace

import pytest

from evoninfer import frozen_import as imp
from evoninfer import frozen_pack as pack


@pytest.fixture
def files(tmp_path, monkeypatch):
    base, ngram, delta, dest = [
        tmp_path / name for name in ("base", "table", "delta", "model")
    ]
    base.write_bytes(b"GGUF")
    ngram.write_bytes(b"ngrams")
    delta.write_bytes(
        pack.MAGIC
        + pack.RECORD.pack(pack.COPY, 0, 4)
        + pack.RECORD.pack(pack.INSERT, 0, 1)
        + b"!"
    )
    for key, data in (
        ("BASE", base.read_bytes()),
        ("NGRAM", ngram.read_bytes()),
        ("DELTA", delta.read_bytes()),
        ("EXPERT", b"GGUF!"),
    ):
        monkeypatch.setattr(
            pack, key, (len(data), hashlib.sha256(data).hexdigest())
        )
    return base, ngram, delta, dest


def interrupt(event):
    def stop(status):
        if status == event:
            raise InterruptedError(event)

    return stop


@pytest.mark.parametrize(
    "when", ["table_verified", "expert_verified", "published"]
)
def test_retry_with_existing_checkpoint(files, when):
    base, table, delta, dest = files
    with pytest.raises(InterruptedError):
        imp.install(*files, report=interrupt(when))
    stage = imp._pending(dest)
    installed = when == "published"
    assert dest.exists() == installed and stage.exists() != installed
    checkpoint = dest if installed else stage
    inode = (checkpoint / pack.SECOND).stat().st_ino
    assert not table.samefile(checkpoint / pack.SECOND)
    table.unlink()
    if when != "table_verified":
        base.unlink()
        delta.unlink()
    events = []
    assert imp.install(*files, report=events.append).read_bytes() == b"GGUF!"
    assert not stage.exists() and (dest / pack.SECOND).stat().st_ino == inode
    assert (
        events
        == {
            "table_verified": ["table_reused", "expert_verified", "published"],
            "expert_verified": ["table_reused", "expert_reused", "published"],
            "published": ["already_verified"],
        }[when]
    )


@pytest.mark.parametrize(
    "damage", ["short", "same_size", "table", "both", "sync"]
)
def test_repair_only_damaged_staging_files(files, monkeypatch, damage):
    dest = files[-1]
    stage = imp._pending(dest)
    with pytest.raises(InterruptedError):
        imp.install(*files, report=interrupt("expert_verified"))
    if damage in ("short", "both"):
        (stage / pack.FIRST).write_bytes(b"G")
    elif damage == "same_size":
        (stage / pack.FIRST).write_bytes(b"GGUF?")
    if damage in ("table", "both"):
        (stage / pack.SECOND).write_bytes(b"ngram?")
    if damage == "sync":
        with monkeypatch.context() as m:

            def fail(_):
                raise OSError(errno.EIO, "sync")

            m.setattr(imp.os, "fsync", fail)
            with pytest.raises(OSError, match="sync"):
                imp.install(*files)
        assert not dest.exists()
    events = []
    imp.install(*files, report=events.append)
    assert events[0] == (
        "table_verified" if damage in ("table", "both") else "table_reused"
    )
    assert events[1] == (
        "expert_reused" if damage in ("table", "sync") else "expert_verified"
    )
    assert (dest / pack.FIRST).read_bytes() == b"GGUF!"
    assert (dest / pack.SECOND).read_bytes() == b"ngrams"


@pytest.mark.parametrize(
    "damage",
    ["symlink", "hardlink", "fifo", "extra", "marker", "mode", "foreign"],
)
def test_unknown_staging_data_is_never_removed(files, damage):
    base, table, _, dest = files
    stage = imp._pending(dest)
    with pytest.raises(InterruptedError):
        imp.install(*files, report=interrupt("table_verified"))
    path = stage / pack.FIRST
    if damage == "symlink":
        path.symlink_to(base)
    elif damage == "hardlink":
        os.link(base, path)
    elif damage == "fifo":
        os.mkfifo(path)
    elif damage == "extra":
        (stage / "other").write_text("unrelated")
    elif damage == "marker":
        (stage / imp.MARKER).write_bytes(b"unrelated")
    elif damage == "mode":
        stage.chmod(0o755)
    else:
        moved = stage.with_name("foreign")
        stage.rename(moved)
        stage.symlink_to(moved)
    before = sorted(p.name for p in stage.iterdir())
    with pytest.raises(ValueError):
        imp.install(*files)
    assert sorted(p.name for p in stage.iterdir()) == before
    assert not dest.exists()
    assert base.read_bytes() == b"GGUF" and table.read_bytes() == b"ngrams"


def test_concurrent_writer_refused_before_reconstruction(files):
    def contend(event):
        if event == "table_verified":
            with pytest.raises(BlockingIOError):
                imp.install(*files)

    imp.install(*files, report=contend)


def test_empty_target_created_during_import_is_not_replaced(files):
    dest = files[-1]

    def race(event):
        if event == "expert_verified":
            dest.mkdir()

    with pytest.raises(FileExistsError):
        imp.install(*files, report=race)
    assert list(dest.iterdir()) == []
    assert (imp._pending(dest) / pack.FIRST).read_bytes() == b"GGUF!"


def test_damaged_final_is_never_silently_replaced(files):
    target = imp.install(*files)
    target.write_bytes(b"GGUF?")
    with pytest.raises(ValueError):
        imp.install(*files)
    assert target.read_bytes() == b"GGUF?"
    assert not imp._pending(files[-1]).exists()


def test_low_space_before_first_clone(files, monkeypatch):
    monkeypatch.setattr(
        imp.shutil, "disk_usage", lambda path: SimpleNamespace(free=imp.RESERVE)
    )
    with pytest.raises(OSError) as failure:
        imp.install(*files)
    assert failure.value.errno == errno.ENOSPC
    assert [x.name for x in imp._pending(files[-1]).iterdir()] == [imp.MARKER]


def test_partial_write_restart(files, monkeypatch):
    def fail(source, patch, output, expected):
        output.write(b"GG")
        raise OSError(errno.ENOSPC, "write")

    with monkeypatch.context() as m:
        m.setattr(pack, "reconstruct", fail)
        with pytest.raises(OSError, match="write"):
            imp.install(*files)
    assert not files[-1].exists()
    assert imp.install(*files).read_bytes() == b"GGUF!"


@pytest.mark.parametrize("name", [pack.FIRST, pack.SECOND])
def test_intervening_change_cannot_publish_a_different_pair(files, name):
    dest = files[-1]

    def tamper(event):
        if event == "expert_verified":
            target = imp._pending(dest) / name
            replacement = dest.parent / "replacement"
            replacement.write_bytes(b"?" * target.stat().st_size)
            replacement.replace(target)

    with pytest.raises(OSError, match="changed before publication"):
        imp.install(*files, report=tamper)
    assert not dest.exists()
    assert imp.install(*files).read_bytes() == b"GGUF!"


@pytest.fixture
def study(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import qualify_frozen_import as check

    return (
        check,
        check.ROOT
        / "docs/performance/experiments/mac16-frozen-import/attempts/20261220T041119Z-043b831c",
    )


def test_replay_full_import_without_local_model(study):
    check, path = study
    report = check.audit(path)
    assert report == check.load(path.parents[1] / "audit.json")
    assert report["verified_shards_reused"] == 2
    assert report["publication_count"] == 1
    assert not report["product_qualified"]


@pytest.mark.parametrize(
    "change",
    [
        "status",
        "premature",
        "lock",
        "replaced",
        "modified",
        "count",
        "stale",
        "truncated",
        "links",
        "event",
    ],
)
def test_reject_invalid_import_evidence(study, change):
    check, path = study
    rows = check.load(path / "cases.json")["rows"]
    if change == "status":
        rows[0]["exit"] = 0
    elif change == "premature":
        rows[2]["visible"] = True
    elif change == "lock":
        rows[1]["writer_blocked"] = False
    elif change == "replaced":
        rows[3]["identity"][1][0] += 1
    elif change == "modified":
        rows[4]["identity"][0][1] += 1
    elif change == "count":
        rows.pop(1)
    elif change == "stale":
        rows[3]["parent_entries"] = 2
    elif change == "truncated":
        rows[4]["expert_bytes"] -= 1
    elif change == "links":
        rows[0]["table_private"] = False
    else:
        rows[3]["events"].pop()
    with pytest.raises(ValueError):
        check.grade(rows)
