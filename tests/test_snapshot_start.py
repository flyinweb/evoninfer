"""Exercise offline pair verification without real weights or network access."""

import hashlib
import threading
from pathlib import Path

import pytest

from evoninfer import model_files
from evoninfer.store import Store

VARIANT = "GGUF UD-IQ1_S"
KEY = "setup_file_receipts"


@pytest.fixture
def pair(tmp_path, monkeypatch):
    paths = [tmp_path / f"part-{i}.gguf" for i in range(2)]
    files = []
    for path in paths:
        content = path.name.encode()
        path.write_bytes(content)
        files.append(
            dict(
                source=str(path),
                path=path.name,
                size=len(content),
                digest="sha256:" + hashlib.sha256(content).hexdigest(),
            )
        )

    def inventory(variant, receipts, **kwargs):
        return dict(
            directory=str(tmp_path),
            files=[
                dict(
                    item,
                    verified=receipts.get(item["digest"])
                    == model_files._signature(Path(item["source"])),
                )
                for item in files
            ],
        )

    monkeypatch.setattr(model_files, "inventory", inventory)
    return Store(tmp_path / "state.db"), paths


def test_parallel_hash_and_receipt_hit(pair, monkeypatch):
    store, paths = pair
    barrier = threading.Barrier(2, timeout=5)
    original = model_files.verify_file

    def concurrent(*args):
        barrier.wait()
        return original(*args)

    monkeypatch.setattr(model_files, "verify_file", concurrent)
    assert (
        model_files.verified_local_snapshot(store, VARIANT) == paths[0].parent
    )
    assert len(store.setting(KEY)) == 2
    monkeypatch.setattr(
        model_files, "verify_file", lambda *_: pytest.fail("rehash")
    )
    model_files.verified_local_snapshot(store, VARIANT)


def test_corruption_does_not_commit_partial_receipts(pair):
    store, paths = pair
    paths[1].write_bytes(b"x" * paths[1].stat().st_size)
    with pytest.raises(ValueError, match="Integrity check failed"):
        model_files.verified_local_snapshot(store, VARIANT)
    assert store.setting(KEY, {}) == {}


def test_mutation_after_first_digest_is_detected(pair, monkeypatch):
    store, paths = pair
    original = model_files.verify_file
    done = threading.Event()

    def mutate(path, *args):
        result = original(path, *args)
        if path == paths[0]:
            done.set()
        else:
            assert done.wait(5)
            paths[0].write_bytes(b"y" * paths[0].stat().st_size)
        return result

    monkeypatch.setattr(model_files, "verify_file", mutate)
    with pytest.raises(ValueError, match="changed during verification"):
        model_files.verified_local_snapshot(store, VARIANT)
    assert store.setting(KEY, {}) == {}


def test_only_changed_shard_rechecked(pair, monkeypatch):
    store, paths = pair
    model_files.verified_local_snapshot(store, VARIANT)
    paths[0].write_bytes(b"z" * paths[0].stat().st_size)
    checked = []
    original = model_files.verify_file

    def track(path, *args):
        checked.append(path)
        return original(path, *args)

    monkeypatch.setattr(model_files, "verify_file", track)
    with pytest.raises(ValueError, match="Integrity check failed"):
        model_files.verified_local_snapshot(store, VARIANT)
    assert checked == paths[:1]
