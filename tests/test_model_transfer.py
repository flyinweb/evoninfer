"""Exercise the production download path against a fault-injectable HTTP mirror."""

import hashlib
import json
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import unquote

import pytest

from evoninfer import cli, model_files, model_transfer

SPAN = 64 << 10
CHUNK = 4 << 10


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    state = SimpleNamespace(
        lock=threading.Lock(),
        active=0,
        high=0,
        per_file=Counter(),
        file_high=Counter(),
        records=[],
        mode="normal",
        cut=False,
        delay=0.0,
        barrier=None,
        payloads={},
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name = unquote(self.path.split("/")[-1])
            data = state.payloads[name]
            size = len(data)
            header = self.headers.get("Range")
            start, last = 0, size - 1
            if header:
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
                start = int(match[1])
                last = int(match[2]) if match[2] else last
            probe = header == "bytes=0-0"
            if state.mode == "stream":
                header, start, last = None, 0, size - 1
            with state.lock:
                state.records.append(
                    (name, self.headers.get("Range"), start, last)
                )
                state.active += 1
                state.high = max(state.high, state.active)
                state.per_file[name] += 1
                state.file_high[name] = max(
                    state.per_file[name], state.file_high[name]
                )
                cut = (
                    state.mode == "drop"
                    and start == 0
                    and last >= 2 * CHUNK
                    and not state.cut
                )
                state.cut |= cut
            try:
                if state.mode == "limitsize" and last - start + 1 > 2 * CHUNK:
                    self.send_error(503)
                    return
                if state.mode == "capped" and header:
                    last = min(start + 3 * CHUNK - 1, last)
                self.send_response(206 if header else 200)
                if header:
                    wrong = state.mode == "wrong" and not probe
                    self.send_header(
                        "Content-Range", f"bytes {start + wrong}-{last}/{size}"
                    )
                self.send_header("Content-Length", str(last - start + 1))
                self.end_headers()
                if not probe and state.barrier is not None:
                    state.barrier.wait(5)
                stop = min(last + 1, start + CHUNK * 2) if cut else last + 1
                for pos in range(start, stop, CHUNK):
                    self.wfile.write(data[pos : min(pos + CHUNK, stop)])
                    if state.delay and not probe:
                        time.sleep(state.delay)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with state.lock:
                    state.active -= 1
                    state.per_file[name] -= 1

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    root = tmp_path / "models"
    catalog = {}

    def add(name, sizes):
        entries = []
        for index, size in enumerate(sizes):
            filename = f"{name.replace(' ', '-')}-{index}.safetensors"
            payload = random.Random(size + index).randbytes(size)
            state.payloads[filename] = payload
            entries.append(
                dict(
                    path=filename,
                    size=size,
                    digest="sha256:" + hashlib.sha256(payload).hexdigest(),
                )
            )
        catalog[name] = dict(
            repository="local/model", revision="1" * 40, files=entries
        )
        return entries

    monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(model_transfer, "SPAN", SPAN)
    monkeypatch.setattr(model_transfer, "CHECKPOINT", CHUNK * 2)
    monkeypatch.setattr(model_transfer, "CHUNK", CHUNK)
    monkeypatch.setattr(
        model_files, "locations", lambda name: (root / name, [])
    )
    monkeypatch.setattr(model_files, "catalog", lambda: catalog)
    state.add, state.catalog, state.root = add, catalog, root
    try:
        yield state
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join()


def prepare(name, workers=4, check=lambda: None, report=lambda *args: None):
    receipts = {}
    return model_files.prepare(
        model_files.inventory(name, receipts),
        receipts,
        receipts.__setitem__,
        check,
        report,
        workers=workers,
    )


@pytest.mark.parametrize("large", [False, True])
def test_concurrency_on_many_files_and_on_one_shard(mirror, large):
    # Exactly three body requests must reach the mirror before any can finish.
    files = mirror.add("weights", [3 * SPAN] if large else [CHUNK] * 3)
    mirror.barrier = threading.Barrier(3)
    totals = []
    folder = prepare(
        "weights",
        3,
        report=lambda stage, path, done, total: totals.append(done),
    )
    assert mirror.high == 3
    assert max(mirror.file_high.values()) == (3 if large else 1)
    assert totals == sorted(totals) and totals[-1] == sum(
        f["size"] for f in files
    )
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        f["path"] for f in files
    )
    for f in files:
        assert (folder / f["path"]).read_bytes() == mirror.payloads[f["path"]]


@pytest.mark.parametrize("mode", ["drop", "capped", "stream", "limitsize"])
def test_transient_disconnect_short_ranges_and_stream_only_source(mirror, mode):
    (file,) = mirror.add("weights", [2 * SPAN + CHUNK])
    mirror.mode = mode
    dest = prepare("weights") / file["path"]
    assert dest.read_bytes() == mirror.payloads[file["path"]]
    requests = [r[1] for r in mirror.records]
    if mode == "stream":
        assert requests == ["bytes=0-0", None]
    if mode == "drop":
        assert mirror.cut
        assert any(start == 2 * CHUNK for _, _, start, _ in mirror.records)
    if mode == "capped":
        assert len(requests) > 8
    if mode == "limitsize":
        ranges = {end - start + 1 for _, _, start, end in mirror.records}
        assert {SPAN, SPAN // 2, SPAN // 4, SPAN // 8} <= ranges


@pytest.mark.parametrize("mode", ["wrong", "corrupt"])
def test_invalid_ranged_data_never_published(mirror, mode):
    (file,) = mirror.add("weights", [2 * SPAN])
    mirror.mode = mode
    raw = mirror.payloads[file["path"]]
    if mode == "corrupt":
        mirror.payloads[file["path"]] = b"x" + raw[1:]
    with pytest.raises(ValueError, match="invalid range|integrity check"):
        prepare("weights", 3)
    assert not (mirror.root / "weights" / file["path"]).exists()
    assert model_files.inventory("weights", {})["remaining"] == len(raw)
    mirror.mode = "normal"
    mirror.payloads[file["path"]] = raw
    assert (prepare("weights", 2) / file["path"]).read_bytes() == raw


def test_pause_legacy_migration_and_resume_at_lower_concurrency(mirror):
    (file,) = mirror.add("weights", [5 * SPAN + 17])
    dest = mirror.root / "weights" / file["path"]
    dest.parent.mkdir(parents=True)
    tmp = model_files._part(dest)
    prefix = CHUNK + 23
    tmp.write_bytes(mirror.payloads[file["path"]][:prefix])
    paused = threading.Event()

    def check():
        if paused.is_set():
            raise InterruptedError("paused")

    def progress(stage, rel, done, total):
        if done >= SPAN + prefix:
            paused.set()

    mirror.delay = 0.002
    with pytest.raises(InterruptedError, match="paused"):
        prepare("weights", 3, check=check, report=progress)
    assert not dest.exists()
    span, offsets = model_transfer._offsets(tmp, file)
    assert sum(n > 0 for n in offsets) >= 2
    assert 0 < sum(offsets) < file["size"]
    assert model_files.inventory("weights", {})["remaining"] == file[
        "size"
    ] - sum(offsets)
    mirror.records.clear()
    prepare("weights", 1)
    for _, header, start, _end in mirror.records:
        if header != "bytes=0-0":
            assert start == (start // span) * span + offsets[start // span]
    assert dest.read_bytes() == mirror.payloads[file["path"]]


def test_hard_exit_and_cross_process_writer_lock(mirror, tmp_path):
    (file,) = mirror.add("weights", [12 * SPAN])
    folder = mirror.root / "weights"
    tmp = model_files._part(folder / file["path"])
    catalog = tmp_path / "lock.json"
    catalog.write_text(json.dumps(mirror.catalog))
    mirror.delay = 0.008
    code = """
import json, sys
from pathlib import Path
from evoninfer import model_files as m, model_transfer as t
t.SPAN, t.CHECKPOINT, t.CHUNK = 65536, 8192, 4096
m.catalog = lambda: json.loads(Path(sys.argv[1]).read_text())
m.locations = lambda name: (Path(sys.argv[2]), [])
m.prepare(m.inventory("weights", {}), {}, lambda *a:None, lambda:None, lambda *a:None, workers=3)
"""
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(catalog), str(folder)]
    )
    try:
        deadline = time.monotonic() + 8
        while (
            model_transfer.saved_bytes(tmp, file) < 2 * CHUNK
            and time.monotonic() < deadline
        ):
            assert child.poll() is None
            time.sleep(0.005)
        assert model_transfer.saved_bytes(tmp, file) >= 2 * CHUNK
        with pytest.raises(BlockingIOError, match="Another download"):
            prepare("weights", 2)
    finally:
        child.kill()
        child.wait(timeout=5)
    span, offsets = model_transfer._offsets(tmp, file)
    remaining = file["size"] - sum(offsets)
    assert 0 < remaining < file["size"]
    assert model_files.inventory("weights", {})["remaining"] == remaining
    mirror.records.clear()
    mirror.delay = 0
    prepare("weights", 4)
    actual = [(a, b) for _, r, a, b in mirror.records if r != "bytes=0-0"]
    assert sum(b - a + 1 for a, b in actual) == remaining
    assert all(a == (a // span) * span + offsets[a // span] for a, b in actual)
    assert (folder / file["path"]).read_bytes() == mirror.payloads[file["path"]]


def test_cli_uses_configured_paths_and_verifies_again_offline(
    mirror, tmp_path, monkeypatch
):
    locations = {}
    for role, name in (("target", "MLX Q4"), ("draft", "DFlash2")):
        (file,) = mirror.add(name, [2 * SPAN + CHUNK])
        directory = tmp_path / role
        monkeypatch.setenv(f"NANO_{role.upper()}_DIR", str(directory))
        locations[directory / file["path"]] = mirror.payloads[file["path"]]
    assert cli.main(["models", "fetch", "--workers", "2"]) == 0
    assert all(path.read_bytes() == data for path, data in locations.items())
    assert any(r[1] == "bytes=0-0" for r in mirror.records)
    mirror.records.clear()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert cli.main(["models", "fetch", "--workers", "1"]) == 0
    assert not mirror.records


def test_unreadable_checkpoint_never_counts_sparse_holes(mirror):
    (file,) = mirror.add("weights", [3 * SPAN])
    folder = mirror.root / "weights"
    folder.mkdir(parents=True)
    tmp = model_files._part(folder / file["path"])
    tmp.with_name(tmp.name + ".json").write_text("{")
    with tmp.with_name(tmp.name + ".ranges").open("wb") as sparse:
        sparse.seek(file["size"] - 1)
        sparse.write(b"x")
    assert model_files.inventory("weights", {})["remaining"] == file["size"]
    assert (prepare("weights") / file["path"]).read_bytes() == mirror.payloads[
        file["path"]
    ]


def test_completed_ranges_verify_without_source(mirror, monkeypatch):
    (file,) = mirror.add("weights", [2 * SPAN])
    folder = mirror.root / "weights"
    folder.mkdir(parents=True)
    tmp = model_files._part(folder / file["path"])
    tmp.with_name(tmp.name + ".ranges").write_bytes(
        mirror.payloads[file["path"]]
    )
    tmp.with_name(tmp.name + ".json").write_text(
        json.dumps(
            dict(
                digest=file["digest"],
                size=file["size"],
                span=SPAN,
                offsets=[SPAN, SPAN],
            )
        )
    )
    monkeypatch.setattr(
        model_transfer,
        "_open",
        lambda *args: pytest.fail("Completed ranges attempted network I/O"),
    )
    assert model_files.inventory("weights", {})["remaining"] == 0
    assert (
        prepare("weights", 1) / file["path"]
    ).read_bytes() == mirror.payloads[file["path"]]


def test_stream_only_reprice_preserves_old_bytes_until_data_arrives(
    mirror, monkeypatch
):
    import urllib.error

    (file,) = mirror.add("weights", [2 * SPAN])
    dest = mirror.root / "weights" / file["path"]
    dest.parent.mkdir(parents=True)
    tmp = model_files._part(dest)
    tmp.write_bytes(mirror.payloads[file["path"]][:CHUNK])
    mirror.mode = "stream"
    with pytest.raises(ValueError, match="revised download size"):
        prepare("weights")
    assert model_files.inventory("weights", {})["remaining"] == file["size"]

    def unavailable(*args):
        raise urllib.error.HTTPError(
            "https://example.test", 403, "Forbidden", {}, None
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(model_transfer, "_open", unavailable)
        with pytest.raises(ValueError, match="HTTP 403"):
            prepare("weights")
    assert tmp.read_bytes() == mirror.payloads[file["path"]][:CHUNK]
    assert (prepare("weights") / file["path"]).read_bytes() == mirror.payloads[
        file["path"]
    ]


def test_cli_finishes_the_wizards_partial_in_the_same_library(
    mirror, monkeypatch, tmp_path
):
    (file,) = mirror.add("MLX Q4", [4 * SPAN + 17])
    mirror.add("DFlash2", [CHUNK])
    paused = threading.Event()

    def check():
        if paused.is_set():
            raise InterruptedError("paused")

    def stop_at_checkpoint(stage, name, done, total):
        if done >= 3 * CHUNK:
            paused.set()

    with pytest.raises(InterruptedError):
        prepare("MLX Q4", 2, check=check, report=stop_at_checkpoint)
    folder = mirror.root / "MLX Q4"
    remaining = model_files.inventory("MLX Q4", {})["remaining"]
    assert 0 < remaining < file["size"]
    monkeypatch.setenv("NANO_TARGET_DIR", str(folder))
    monkeypatch.setenv("NANO_DRAFT_DIR", str(tmp_path / "draft"))
    mirror.records.clear()
    assert cli.main(["models", "fetch", "--workers", "3"]) == 0
    missing = [
        b - a + 1
        for name, r, a, b in mirror.records
        if name == file["path"] and r != "bytes=0-0"
    ]
    assert sum(missing) == remaining
    assert (folder / file["path"]).read_bytes() == mirror.payloads[file["path"]]


def test_connection_limit_shared_between_simultaneous_shards(
    mirror, monkeypatch
):
    files = mirror.add("weights", [2 * SPAN] * 3)
    lock = threading.Lock()
    active = high = 0
    originals = model_transfer._open

    def fetch(url, start, end):
        response = originals(url, start, end)

        class Response:
            def __enter__(self):
                nonlocal active, high
                with lock:
                    active += 1
                    high = max(high, active)
                return response

            def __exit__(self, *args):
                nonlocal active
                response.close()
                with lock:
                    active -= 1

        return Response()

    monkeypatch.setattr(model_transfer, "_open", fetch)
    mirror.delay = 0.003
    folder = prepare("weights", 2)
    assert high == 2 and active == 0
    for file in files:
        assert (folder / file["path"]).read_bytes() == mirror.payloads[
            file["path"]
        ]


@pytest.mark.parametrize("value", [0, 9, False, "4", 2.5])
def test_invalid_connection_limit_rejected_before_io(value):
    with pytest.raises(ValueError, match="download connections"):
        model_transfer.worker_count(value)
