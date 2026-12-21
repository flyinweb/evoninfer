"""Stage a signed model beside stock and bind it to its reviewed file layout."""

import fcntl
import os
import urllib.request
from pathlib import Path

from evoninfer import (
    config,
    frozen_import,
    model_files,
    model_transfer,
)
from evoninfer import (
    frozen_pack as pack,
)
from evoninfer import (
    weight_channels as channels,
)

PART = 512 << 20


class Sources:
    """Map logical byte offsets onto an immutable Hub file or GitHub parts."""

    def __init__(self, item, file):
        self.primary = f"https://huggingface.co/{channels.REPO}/resolve/{item['revision']}/{file['path']}"
        self.mirror = f"https://github.com/{channels.MIRROR}/releases/download/{item['id']}/{file['path']}"
        self.size = file["size"]
        self.split = file["path"].endswith(".gguf")
        self.fallback = False

    @staticmethod
    def _read(url, start, stop, size):
        req = urllib.request.Request(
            url,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes={start}-{stop - 1}",
            },
        )
        response = urllib.request.urlopen(req, timeout=20)
        try:
            model_transfer._end(response, start, stop, size)
            return response
        except BaseException:
            response.close()
            raise

    def open(self, start, end):
        start = start or 0
        stop = self.size if end is None else end + 1
        if not self.fallback:
            try:
                return self._read(self.primary, start, stop, self.size)
            except (OSError, ValueError) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                self.fallback = True
        if not self.split:
            return self._read(self.mirror, start, stop, self.size)
        index, offset = divmod(start, PART)
        size = min(PART, self.size - index * PART)
        limit = min(stop - index * PART, size)
        response = self._read(
            f"{self.mirror}.part{index + 1:03d}", offset, limit, size
        )
        actual = model_transfer._end(response, offset, limit, size)
        response.status = 206
        del response.headers["Content-Range"]
        response.headers["Content-Range"] = (
            f"bytes {start}-{index * PART + actual - 1}/{self.size}"
        )
        return response


def inventory(name, stock, receipts, library, source):
    """Choose an incremental or full plan without modifying stock files."""
    item = channels.entry(name)
    root = (
        library / "evoninfer-models"
        if library
        else config.state_dir() / "models"
    ) / "evon-weights"
    target = root / name
    present = target.exists()
    base = {f["digest"]: f["source"] for f in stock["files"]}
    inputs = [base.get("sha256:" + d) for _, d in (pack.BASE, pack.NGRAM)]
    local_pair = source and all(
        (source / f["file"]).is_file() for f in item["files"]
    )
    delta = bool(
        not present and not local_pair and item["delta"] and all(inputs)
    )
    if delta:
        ancestor = root
        while not ancestor.exists():
            ancestor = ancestor.parent
        # clonefile requires the stock table and upgrade on one volume.
        delta = Path(inputs[1]).stat().st_dev == ancestor.stat().st_dev
    folder = (
        target
        if present
        else root / ("." + name + (".delta" if delta else ".download"))
    )
    if folder.is_symlink() or root.is_symlink():
        raise ValueError(
            "Choose a private model library without symbolic links."
        )
    files = [item["delta"]] if delta else item["files"]
    spec = dict(
        repository=channels.REPO,
        revision=item["revision"],
        files=[
            dict(
                path=f["file"], size=f["bytes"], digest="sha256:" + f["sha256"]
            )
            for f in files
        ],
    )
    result = model_files.inventory(
        name,
        receipts,
        library=library,
        source_folder=None if present else source,
        install_dir=folder,
        spec=spec,
    )
    if present and not all(f["source"] for f in result["files"]):
        raise ValueError(
            "Incomplete IQ1 installation. Choose another model library for a verified copy."
        )
    result.update(
        release=name,
        install_target=str(target),
        mode="delta" if delta else "full",
        base_files=inputs if delta else [],
    )
    if delta:
        result["disk_bytes"] += pack.EXPERT[0] + frozen_import.RESERVE
    return result


def manifest(item):
    """Bind the private installation to the signed shard pair."""
    if channels.contract(item) == (pack.EXPERT, pack.NGRAM):
        return frozen_import._manifest(item["id"])
    return channels.canonical(item)


def prepare(snapshot, receipts, save, check, report, *, workers, observe=None):
    """Publish the verified model without replacing the original."""
    item = channels.entry(snapshot["release"])
    folder = Path(snapshot["directory"])
    target = Path(snapshot["install_target"])
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    if (
        folder.is_symlink()
        or folder.stat().st_mode & 0o077
        or folder.stat().st_uid != os.getuid()
    ):
        raise ValueError("The IQ1 model folder must be private.")
    model_files.prepare(
        snapshot,
        receipts,
        save,
        check,
        report,
        workers=workers,
        observe=observe,
    )
    check()
    if snapshot["mode"] == "delta":

        def notify(stage):
            check()
            report(
                "Reconstructing", stage, snapshot["bytes"], snapshot["bytes"]
            )

        frozen_import.install(
            *map(Path, snapshot["base_files"]),
            folder / item["delta"]["file"],
            target,
            report=notify,
        )
    else:
        with (
            frozen_import._directory(folder.parent) as parent,
            frozen_import._directory(folder) as private,
        ):
            fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(private, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = folder / frozen_import.MARKER
            if folder != target and not marker.exists():
                with marker.open("xb") as stream:
                    stream.write(manifest(item))
                    stream.flush()
                    os.fsync(stream.fileno())
            if (
                set(os.listdir(private))
                != {pack.FIRST, pack.SECOND, marker.name}
                or marker.is_symlink()
                or marker.read_bytes() != manifest(item)
            ):
                raise ValueError(
                    "Invalid IQ1 installation. Choose another model library."
                )
            if folder != target:
                os.fsync(private)
                frozen_import._exclusive(parent, folder.name, target.name)
                os.fsync(parent)
    return target
