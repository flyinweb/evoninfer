"""Inspect, resume and verify the immutable files in a local setup plan."""

import errno
import functools
import hashlib
import http.client
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from evoninfer import config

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


def _full_download(tmp):
    return tmp.with_name(tmp.name + ".full")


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


def inventory(name, receipts, *, library=None, source_folder=None):
    """Price a single snapshot, distinguishing size matches from verified data."""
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
    if source_folder:
        sources = [
            source_folder / spec["repository"].split("/")[-1],
            source_folder,
            *sources,
        ]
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
            for root in ([folder] if library else roots)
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
        partial = _size(_part(dest))
        resume = (
            max(0, partial)
            if partial <= size and not _full_download(_part(dest)).exists()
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


def _download(url, tmp, size, check, progress):
    offset = max(0, _size(tmp))
    if size == 0:
        tmp.touch(exist_ok=True)
    if _full_download(tmp).exists():
        offset = 0
    if offset > size:
        tmp.unlink()
        offset = 0
    attempts = 0
    while offset < size:
        check()
        headers = {
            "Accept-Encoding": "identity",
            "User-Agent": "evoninfer-setup/0.1",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=20
            ) as src:
                if src.status == 206:
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)",
                        src.headers.get("Content-Range", ""),
                    )
                    if (
                        not match
                        or int(match[1]) != offset
                        or int(match[3]) != size
                        or not offset <= int(match[2]) < size
                    ):
                        raise ValueError(
                            "The model mirror returned an invalid range. Retry the download."
                        )
                elif src.status == 200:
                    if offset:
                        _full_download(tmp).touch()
                        raise ValueError(
                            "The source requires a full download. Review the revised download size to continue."
                        )
                    offset = 0
                else:
                    raise ValueError("Unexpected model download response")
                initial = offset
                with tmp.open("ab" if offset else "wb") as out:
                    while data := src.read(CHUNK):
                        check()
                        if offset + len(data) > size:
                            raise ValueError(
                                "Received more bytes than the pinned model file size"
                            )
                        out.write(data)
                        offset += len(data)
                        progress(offset)
                if offset == initial:
                    raise OSError("The model download stopped making progress")
                attempts = 0
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
        ) as exc:
            if isinstance(exc, OSError) and exc.errno in (
                errno.ENOSPC,
                errno.EROFS,
                errno.EACCES,
            ):
                raise ValueError(
                    "The model disk is full or read-only. Check the volume and resume."
                ) from exc
            if isinstance(exc, InterruptedError):
                raise
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (
                400,
                401,
                403,
                404,
            ):
                raise ValueError(
                    f"Model source returned HTTP {exc.code}. Retry when the pinned snapshot is accessible."
                ) from exc
            attempts += 1
            if attempts > 3:
                raise ValueError(
                    "Download interrupted. Resume to continue from the saved bytes."
                ) from exc
            time.sleep(attempts / 2)
            offset = max(0, _size(tmp))


def prepare(snapshot, receipts, save, check, report):
    """Publish verified files atomically and reuse read-only sources in place."""
    folder = Path(snapshot["directory"])

    def check_volume():
        anchor = Path(snapshot["volume_anchor"])
        if not anchor.is_dir() or anchor.stat().st_dev != snapshot["volume"]:
            raise ValueError(
                "The selected disk changed. Reconnect it and review the file plan."
            )

    total = snapshot["bytes"]
    completed = 0
    for file in snapshot["files"]:
        check()
        check_volume()
        rel = file["path"]
        dest = folder / rel
        source = Path(file["source"]) if file["source"] else None
        report("Verifying" if source else "Downloading", rel, completed, total)
        if source:
            if receipts.get(file["digest"]) != _signature(source):
                try:
                    save(file["digest"], verify_file(source, file, check))
                except ValueError:
                    save("rejected:" + file["digest"], _signature(source))
                    raise
            if source != dest:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = _part(dest)
                tmp.unlink(missing_ok=True)
                try:
                    os.link(source.resolve(), tmp)
                except OSError:
                    with source.open("rb") as src, tmp.open("xb") as out:
                        while data := src.read(4 * CHUNK):
                            check()
                            out.write(data)
                save(file["digest"], verify_file(tmp, file, check))
                check_volume()
                os.replace(tmp, dest)
        else:
            if dest.exists():
                raise ValueError(
                    f"A different file already exists at {dest}. Move it aside or select the pinned snapshot."
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = _part(dest)
            url = f"https://huggingface.co/{snapshot['repository']}/resolve/{snapshot['revision']}/{urllib.parse.quote(rel)}"
            _download(
                url,
                tmp,
                file["size"],
                check,
                lambda n, name=rel, base=completed: report(
                    "Downloading", name, base + n, total
                ),
            )
            report("Verifying", rel, completed + file["size"], total)
            try:
                verify_file(tmp, file, check)
            except ValueError as exc:
                tmp.unlink(missing_ok=True)
                raise ValueError(
                    f"Downloaded bytes failed the integrity check for {rel}. Retry this file."
                ) from exc
            check_volume()
            os.replace(tmp, dest)
            _full_download(tmp).unlink(missing_ok=True)
        save(file["digest"], _signature(dest))
        completed += file["size"]
        report("Verified", rel, completed, total)
    return folder
