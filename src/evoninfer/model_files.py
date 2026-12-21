"""Inspect, resume and verify the immutable files in a local setup plan."""

import fcntl
import functools
import hashlib
import json
import os
import shutil
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from evoninfer import config, model_transfer

CHUNK = 1024 * 1024


@functools.lru_cache(maxsize=1)
def catalog():
    """Read the file and digest lock shipped with this version."""
    return json.loads((config.DATA / "setup-files.json").read_text())


def locations(name):
    """Resolve the writable library and possible read-only snapshot sources."""
    spec = catalog()[name]
    root = config.state_dir() / "models"
    repo, rev = spec["repository"], spec["revision"]
    managed = root / "snapshots" / repo / rev
    hub = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
            / "hub",
        )
    )
    sources = [hub / ("models--" + repo.replace("/", "--")) / "snapshots" / rev]
    for role, pinned in config.MODEL_FILES.items():
        if (repo, rev) == pinned:
            existing = config.model_path(role)
            default = root / repo.split("/")[-1]
            if existing == default and not default.is_symlink():
                managed = default
            else:
                sources.insert(0, existing)
    return managed, sources


def _size(path):
    try:
        return path.stat().st_size if path.is_file() else -1
    except OSError:
        return -1


def _part(path):
    return path.with_name("." + path.name + ".evoninfer-part")


def _signature(path):
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def directory(value):
    """Resolve an existing user-selected folder without writing into it."""
    if value == "":
        return None
    if not isinstance(value, str) or len(value) > 4096 or "\x00" in value:
        raise ValueError("Choose an existing local folder")
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(
            "Enter an existing absolute folder path or choose a folder on this Mac"
        )
    return path.resolve()


def _snapshot_paths(name, library, source_folder, install_dir=None):
    """Resolve only the selected library, import folder and pinned caches."""
    spec = catalog()[name]
    folder, sources = locations(name)
    base = (
        library / "evoninfer-models"
        if library
        else config.state_dir() / "models"
    )
    if library:
        sources = [folder, *sources]
        folder = base / spec["repository"] / spec["revision"]
    if install_dir is not None:
        sources = [folder, *sources]
        folder = install_dir
    if source_folder:
        sources = [
            source_folder / spec["repository"].split("/")[-1],
            source_folder,
            *sources,
        ]
    return base, folder, sources


def _shared_shards(spec, file, library, source_folder):
    """Find byte-identical GGUF shards under other pinned quantization names."""
    if not file["path"].endswith(".gguf") or not file["digest"].startswith(
        "sha256:"
    ):
        return
    for name, other in catalog().items():
        if other is spec or other["repository"] != spec["repository"]:
            continue
        for candidate in other["files"]:
            if (
                candidate["digest"] == file["digest"]
                and candidate["size"] == file["size"]
                and candidate["path"].endswith(".gguf")
            ):
                _, folder, sources = _snapshot_paths(
                    name, library, source_folder
                )
                for root in [folder, *sources]:
                    yield root / candidate["path"]


def inventory(
    name,
    receipts,
    *,
    library=None,
    source_folder=None,
    install_dir=None,
    spec=None,
):
    """Price a single snapshot, distinguishing size matches from verified data."""
    if spec is None:
        spec = catalog()[name]
        base, folder, sources = _snapshot_paths(
            name, library, source_folder, install_dir
        )
    else:
        base = folder = install_dir
        sources = [source_folder] if source_folder else []
    roots = [folder, *sources]

    def usable(path, file):
        return _size(path) == file["size"] and receipts.get(
            "rejected:" + file["digest"]
        ) != _signature(path)

    # A damaged existing snapshot stays intact. Rebuild in a separate managed directory.
    rejected = [
        f
        for f in spec["files"]
        if any(
            path.exists()
            and not usable(path, f)
            and (root == folder or "rejected:" + f["digest"] in receipts)
            for root in roots
            for path in [root / f["path"]]
        )
    ]
    if rejected and install_dir is not None:
        raise ValueError(
            f"The configured model folder contains a damaged file. Use Model setup to repair a separate copy or move the file aside: {folder}"
        )
    if rejected:
        repair_id = hashlib.sha256(
            json.dumps(
                [
                    (f["digest"], receipts.get("rejected:" + f["digest"]))
                    for f in rejected
                ]
            ).encode()
        ).hexdigest()[:16]
        folder = (
            base / "repairs" / spec["repository"] / spec["revision"] / repair_id
        )
        roots.insert(0, folder)
    complete = next(
        (
            root
            for root in (
                [folder] if library or install_dir is not None else roots
            )
            if all(usable(root / f["path"], f) for f in spec["files"])
        ),
        None,
    )
    result = []
    for file in spec["files"]:
        rel, size = file["path"], file["size"]
        dest = folder / rel
        source = next(
            (
                root / rel
                for root in ([complete] if complete else roots)
                if usable(root / rel, file)
            ),
            None,
        )
        if source is None and name in catalog():
            source = next(
                (
                    path
                    for path in _shared_shards(
                        spec, file, library, source_folder
                    )
                    if usable(path, file)
                ),
                None,
            )
        resume = (
            model_transfer.saved_bytes(_part(dest), file)
            if source is None
            else 0
        )
        verified = source is not None and receipts.get(
            file["digest"]
        ) == _signature(source)
        result.append(
            dict(
                **file,
                source=str(source) if source else None,
                verified=verified,
                copy=bool(source and not complete and source != dest),
                remaining=0 if source else size - resume,
                partial=resume,
            )
        )
    ancestor = complete or folder
    while not ancestor.exists():
        ancestor = ancestor.parent
    return dict(
        name=name,
        repository=spec["repository"],
        revision=spec["revision"],
        directory=str(complete or folder),
        destination=str(folder),
        files=result,
        bytes=sum(f["size"] for f in result),
        remaining=sum(f["remaining"] for f in result),
        # Reserve the ordinary-copy size even if the filesystem can hard-link.
        disk_bytes=sum(
            f["size"] if f["copy"] else f["remaining"] for f in result
        ),
        writable=(
            complete is not None or os.access(ancestor, os.W_OK | os.X_OK)
        ),
        free_bytes=shutil.disk_usage(ancestor).free,
        volume=ancestor.stat().st_dev,
        volume_anchor=str(ancestor),
    )


def verify_file(path, file, check):
    """Verify file contents and stable metadata against a locked model entry."""
    method, expected = file["digest"].split(":")
    h = (
        hashlib.sha256()
        if method == "sha256"
        else hashlib.sha1(
            f"blob {file['size']}\0".encode(), usedforsecurity=False
        )
    )
    before = _signature(path)
    with path.open("rb") as src:
        while data := src.read(4 * CHUNK):
            check()
            h.update(data)
    if (
        before != _signature(path)
        or before[2] != file["size"]
        or h.hexdigest() != expected
    ):
        raise ValueError(
            f"Integrity check failed for {file['path']}. Review again to fetch a verified copy into a separate directory."
        )
    return before


class MissingSnapshot(ValueError):
    """The requested local snapshot is absent or incomplete."""


def verified_local_snapshot(store, variant, library=None):
    """Resolve installed weights offline. Never start a transfer from serve."""
    receipts = store.setting("setup_file_receipts", {})
    pack = inventory(variant, receipts, library=library)
    folder = Path(pack["directory"])
    if not all(
        item["source"] and Path(item["source"]) == folder / item["path"]
        for item in pack["files"]
    ):
        raise MissingSnapshot(
            f"Prepare {variant} in Server > Model setup. No complete local snapshot was found."
        )
    files = pack["files"]
    if (
        variant == "GGUF UD-IQ1_S"
        and len(files) == 2
        and not any(item["verified"] for item in files)
    ):
        # Only the first check of this split model needs a second read buffer.
        # Never expose a partial pair or use SQLite from the worker threads.
        def verify(item):
            return verify_file(folder / item["path"], item, lambda: None)

        with ThreadPoolExecutor(max_workers=2) as pool:
            signatures = list(pool.map(verify, files))
        for item, signature in zip(files, signatures, strict=True):
            if signature != _signature(folder / item["path"]):
                raise ValueError(
                    "Model files changed during verification. Retry setup."
                )
            receipts[item["digest"]] = signature
        store.set("setup_file_receipts", receipts)
        return folder
    for item in files:
        if not item["verified"]:
            receipts[item["digest"]] = verify_file(
                folder / item["path"], item, lambda: None
            )
            store.set("setup_file_receipts", receipts)
    return folder


def prepare(
    snapshot,
    receipts,
    save,
    check,
    report,
    *,
    workers=model_transfer.DEFAULT_WORKERS,
    observe=None,
):
    """Verify a snapshot with a single connection budget across all its files."""
    workers = model_transfer.worker_count(workers)
    folder = Path(snapshot["directory"])
    anchor = Path(snapshot["volume_anchor"])

    def check_volume():
        if not anchor.is_dir() or anchor.stat().st_dev != snapshot["volume"]:
            raise ValueError(
                "The selected disk changed. Reconnect it and review the file plan."
            )

    check()
    check_volume()
    with _writer(folder):
        _prepare_files(
            snapshot,
            folder,
            workers,
            receipts,
            save,
            check,
            check_volume,
            report,
            observe,
        )
    return folder


@contextmanager
def _writer(folder):
    folder.mkdir(parents=True, exist_ok=True)
    directory_fd = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BlockingIOError(
                "Another download is using this model folder. Resume after it finishes."
            ) from None
        yield
    finally:
        os.close(directory_fd)


def _prepare_files(
    snapshot,
    folder,
    workers,
    receipts,
    save,
    check,
    check_volume,
    report,
    observe,
):
    lock = threading.RLock()
    stopped = threading.Event()
    amounts = {
        f["path"]: model_transfer.saved_bytes(_part(folder / f["path"]), f)
        if not f["source"]
        else 0
        for f in snapshot["files"]
    }

    def active():
        with lock:
            if stopped.is_set():
                raise InterruptedError("Download stopped")
            check()

    def receipt(digest, signature):
        with lock:
            save(digest, signature)

    def prepare_one(file, network):
        rel = file["path"]
        dest = folder / rel
        source = Path(file["source"]) if file["source"] else None
        tmp = _part(dest)

        connections = 0

        @contextmanager
        def streaming():
            # Count only validated HTTP response bodies, not queued workers,
            # range probes, local verification or retry backoff.
            nonlocal connections
            with lock:
                connections += 1
                progress("Downloading")
            try:
                yield
            finally:
                with lock:
                    connections -= 1
                    progress("Downloading" if connections else "Waiting")

        def progress(stage, delta=0):
            with lock:
                if stage == "Verified":
                    amounts[rel] = file["size"]
                else:
                    amounts[rel] += delta
                if observe:
                    observe(
                        rel,
                        stage,
                        amounts[rel],
                        delta,
                        connections,
                        bool(source),
                    )
                if stage != "Waiting":
                    report(stage, rel, sum(amounts.values()), snapshot["bytes"])

        active()
        check_volume()
        if source is None and dest.exists():
            # A CLI or another window may have finished after the review.
            source = dest
        progress("Verifying" if source else "Downloading")
        if source:
            with lock:
                known = receipts.get(file["digest"]) == _signature(source)
            if not known:
                try:
                    signature = verify_file(source, file, active)
                except ValueError:
                    receipt("rejected:" + file["digest"], _signature(source))
                    raise
                receipt(file["digest"], signature)
            if source != dest:
                dest.parent.mkdir(parents=True, exist_ok=True)
                progress("Copying")
                copy = tmp.with_name(tmp.name + ".copy")
                copy.unlink(missing_ok=True)
                try:
                    try:
                        if snapshot.get("release"):
                            raise OSError(
                                "Private model files cannot be linked"
                            )
                        os.link(source.resolve(), copy)
                    except OSError:
                        with source.open("rb") as src, copy.open("xb") as out:
                            while data := src.read(4 * CHUNK):
                                active()
                                out.write(data)
                    verify_file(copy, file, active)
                    check_volume()
                    os.replace(copy, dest)
                finally:
                    copy.unlink(missing_ok=True)
                model_transfer.cleanup(tmp)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            endpoint = os.environ.get(
                "HF_ENDPOINT", "https://huggingface.co"
            ).rstrip("/")
            url = f"{endpoint}/{snapshot['repository']}/resolve/{snapshot['revision']}/{urllib.parse.quote(rel)}"
            if snapshot.get("release"):
                from evoninfer import weight_channels, weight_install

                url = weight_install.Sources(
                    weight_channels.entry(snapshot["release"]), file
                )
            staging = model_transfer.download(
                network,
                workers,
                url,
                tmp,
                file,
                active,
                lambda n: progress("Downloading", n),
                streaming,
            )
            progress("Verifying")
            try:
                verify_file(staging, file, active)
            except ValueError as exc:
                model_transfer.cleanup(tmp)
                progress("Integrity check failed")
                raise ValueError(
                    f"Downloaded bytes failed the integrity check for {rel}. Retry this file."
                ) from exc
            active()
            check_volume()
            os.replace(staging, dest)
            model_transfer.cleanup(tmp)
        receipt(file["digest"], _signature(dest))
        progress("Verified")

    # Coordinators wait for ranges in a separate pool. Only network workers
    # open HTTP connections, including range probes and single-stream fallback.
    file_workers = (
        workers if any(not f["source"] for f in snapshot["files"]) else 1
    )
    with (
        ThreadPoolExecutor(workers) as network,
        ThreadPoolExecutor(file_workers) as files,
    ):
        futures = [
            files.submit(prepare_one, file, network)
            for file in snapshot["files"]
        ]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stopped.set()
            for future in futures:
                future.cancel()
