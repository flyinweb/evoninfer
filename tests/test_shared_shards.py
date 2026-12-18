"""Exercise pinned Qwen4 table reuse without downloading model weights."""

import hashlib
import os
from pathlib import Path

import pytest

from evoninfer import model_files, paged_model


def test_pinned_qwen_profiles_share_only_the_table():
    lock = model_files.catalog()
    low, balanced = (
        lock[v]["files"] for v in (paged_model.VARIANT, paged_model.BALANCED)
    )
    assert low[0]["digest"] != balanced[0]["digest"]
    assert low[1]["digest"] == balanced[1]["digest"]
    assert low[1]["size"] == balanced[1]["size"] == 11520258240
    assert low[1]["path"] != balanced[1]["path"]


@pytest.fixture
def shards(tmp_path, monkeypatch):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    lock = {}
    for variant in ("iq1", "iq2"):

        def entry(name, data, variant=variant):
            return dict(
                path=f"{variant}/{name}.gguf",
                size=len(data),
                digest="sha256:" + hashlib.sha256(data).hexdigest(),
            )

        lock[variant] = dict(
            repository="test/qwen",
            revision="a" * 40,
            files=[entry("model", variant.encode()), entry("table", b"table")],
        )
    monkeypatch.setattr(model_files, "catalog", lambda: lock)
    root = model_files.locations("iq1")[0]
    (root / "iq1").mkdir(parents=True)
    (root / "iq1/table.gguf").write_bytes(b"table")
    (root / "iq1/model.gguf").write_bytes(b"iq1")
    return root, lock


def prepare(plan, receipts):
    return model_files.prepare(
        plan, receipts, receipts.__setitem__, lambda: None, lambda *a: None
    )


@pytest.mark.parametrize("fallback", [False, True])
def test_reuse_is_offline_verified_and_keeps_native_filenames(
    shards, monkeypatch, fallback
):
    root, _ = shards
    initial = model_files.inventory("iq2", {})
    assert initial["remaining"] == 3 and initial["disk_bytes"] == 8
    assert not initial["files"][0]["source"]
    (root / "iq2").mkdir()
    (root / "iq2/model.gguf").write_bytes(b"iq2")
    plan = model_files.inventory("iq2", {})
    assert plan["remaining"] == 0 and plan["disk_bytes"] == 5
    assert plan["files"][1]["copy"] and not plan["files"][1]["verified"]
    if fallback:

        def unavailable(*args):
            raise OSError("No hard links on this volume")

        monkeypatch.setattr(os, "link", unavailable)
    monkeypatch.setattr(
        model_files.model_transfer,
        "download",
        lambda *a: pytest.fail("Network used"),
    )
    receipts = {}
    assert prepare(plan, receipts) == root
    src, dest = root / "iq1/table.gguf", root / "iq2/table.gguf"
    assert src.read_bytes() == dest.read_bytes() == b"table"
    assert src.samefile(dest) != fallback
    exact = model_files.inventory("iq2", receipts)
    assert exact["disk_bytes"] == 0 and exact["files"][1]["verified"]
    assert Path(exact["files"][1]["source"]) == dest


def test_invalid_sibling_is_not_installed_or_selected_again(shards):
    root, _ = shards
    (root / "iq2").mkdir()
    (root / "iq2/model.gguf").write_bytes(b"iq2")
    (root / "iq1/table.gguf").write_bytes(b"wrong")
    receipts = {}
    with pytest.raises(ValueError, match="Integrity"):
        prepare(model_files.inventory("iq2", receipts), receipts)
    assert not (root / "iq2/table.gguf").exists()
    assert model_files.inventory("iq2", receipts)["remaining"] == 5


def test_cross_revision_library_requires_same_pinned_repo_and_digest(
    shards, tmp_path
):
    _, lock = shards
    lock["iq1"]["revision"] = "b" * 40
    directory = tmp_path / "evoninfer-models/test/qwen" / ("b" * 40) / "iq1"
    directory.mkdir(parents=True)
    sibling = directory / "table.gguf"
    sibling.write_bytes(b"table")

    def find():
        return model_files.inventory("iq2", {}, library=tmp_path)["files"][1][
            "source"
        ]

    assert find() == str(sibling)
    lock["iq1"]["repository"] = "other/qwen"
    assert find() is None
    lock["iq1"]["repository"] = "test/qwen"
    lock["iq1"]["files"][1]["digest"] = "sha256:" + "0" * 64
    assert find() is None
