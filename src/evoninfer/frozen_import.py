"""Crash-recoverable local installation of the frozen two-shard IQ1 candidate."""

import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from evoninfer import frozen_pack as pack

MARKER = "evon-iq1.json"
RESERVE = 256 << 20


def _manifest(name):
    return json.dumps(
        dict(
            format="evon-iq1-import-v1",
            destination=name,
            expert=pack.EXPERT,
            ngram=pack.NGRAM,
            base=pack.BASE,
            delta=pack.DELTA,
        ),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _pending(destination):
    token = hashlib.sha256(os.fsencode(destination.name)).hexdigest()
    return destination.with_name(f".evon-iq1-{token}.pending")


@contextmanager
def _directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        yield fd
    finally:
        os.close(fd)


def _exclusive(parent, source, target):
    """Never replace an intervening directory, including an empty one."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flag = libc.renameatx_np, 4  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        rename, flag = libc.renameat2, 1  # RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "Atomic exclusive rename is unavailable.")
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(parent, os.fsencode(source), parent, os.fsencode(target), flag):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _owned(folder, manifest):
    """Refuse to clean an unknown tree or follow a link inside a stale import."""
    info = folder.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("Expected a private IQ1 import directory.")
    for child in folder.iterdir():
        item = child.lstat()
        if (
            child.name not in {MARKER, pack.FIRST, pack.SECOND}
            or not stat.S_ISREG(item.st_mode)
            or item.st_nlink != 1
            or item.st_uid != os.getuid()
        ):
            raise ValueError("Unexpected file in IQ1 import directory.")
    marker = folder / MARKER
    if (
        not marker.exists()
        or marker.stat().st_size != len(manifest)
        or marker.read_bytes() != manifest
    ):
        raise ValueError(
            "Unrecognized IQ1 import. Choose a different destination."
        )


def _identity(path):
    info = path.lstat()
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _checked_file(path, expected):
    before = _identity(path)
    pack.verify(path, expected)
    if before != _identity(path):
        raise OSError("IQ1 shard changed during verification.")
    return before


def _verified(path, expected):
    if not path.exists():
        return False
    try:
        return _checked_file(path, expected)
    except ValueError:
        # Only private, explicitly marked staging files can be discarded.
        path.unlink()
        return False


def _sync(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _prepare(stage, base, ngram, delta, report):
    target, table = stage / pack.FIRST, stage / pack.SECOND
    expert_ready = _verified(target, pack.EXPERT)
    table_ready = _verified(table, pack.NGRAM)
    required = 0 if expert_ready else pack.EXPERT[0]
    if not table_ready and sys.platform != "darwin":
        required += pack.NGRAM[0]
    if required and shutil.disk_usage(stage).free < required + RESERVE:
        raise OSError(
            errno.ENOSPC, "Insufficient space to complete the IQ1 import."
        )
    if not table_ready:
        if not ngram.is_file():
            raise ValueError("Expected a regular IQ1 n-gram shard.")
        pack.clone_table(ngram, table)
        table_ready_stamp = _checked_file(table, pack.NGRAM)
    else:
        table_ready_stamp = table_ready
    _sync(table)
    report("table_reused" if table_ready else "table_verified")
    if not expert_ready:
        for path, identity in ((delta, pack.DELTA), (base, pack.BASE)):
            if not path.is_file():
                raise ValueError("Expected a regular IQ1 source file.")
            pack.verify(path, identity)
        with (
            base.open("rb") as source,
            delta.open("rb") as patch,
            target.open("xb") as output,
        ):
            pack.reconstruct(source, patch, output, pack.EXPERT)
            output.flush()
            os.fsync(output.fileno())
        expert_ready_stamp = _checked_file(target, pack.EXPERT)
    else:
        _sync(target)
        expert_ready_stamp = expert_ready
    report("expert_reused" if expert_ready else "expert_verified")
    if (_identity(table), _identity(target)) != (
        table_ready_stamp,
        expert_ready_stamp,
    ):
        raise OSError("IQ1 checkpoint changed before publication.")


def install(base, ngram, delta, destination, *, report=lambda status: None):
    """Resume whole verified shards under a single writer and publish once.

    The destination must be inside a trusted model store. An interrupted
    attempt can leave one private checkpoint. Revalidation is mandatory on
    every retry, including when the final rename already succeeded.
    """
    destination = Path(destination)
    if destination.name in ("", ".."):
        raise ValueError("A named IQ1 destination is required.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = _pending(destination)
    manifest = _manifest(destination.name)
    with _directory(destination.parent) as parent:
        try:
            fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise BlockingIOError(
                errno.EBUSY, "A model import is already in progress."
            ) from None
        if destination.exists() or destination.is_symlink():
            _owned(destination, manifest)
            first = _checked_file(destination / pack.FIRST, pack.EXPERT)
            _checked_file(destination / pack.SECOND, pack.NGRAM)
            if first != _identity(destination / pack.FIRST):
                raise OSError(
                    "Installed IQ1 shard changed during verification."
                )
            os.fsync(parent)
            report("already_verified")
            return destination / pack.FIRST
        if not stage.exists() and not stage.is_symlink():
            with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
                folder = Path(tmp)
                marker = folder / MARKER
                marker.write_bytes(manifest)
                _sync(marker)
                with _directory(folder) as private:
                    os.fsync(private)
                _exclusive(parent, folder.name, stage.name)
                os.fsync(parent)
        _owned(stage, manifest)
        with _directory(stage) as private:
            _prepare(stage, Path(base), Path(ngram), Path(delta), report)
            _owned(stage, manifest)
            if not os.path.samestat(
                os.fstat(parent), destination.parent.stat()
            ) or not os.path.samestat(os.fstat(private), stage.lstat()):
                raise OSError("IQ1 destination changed during import.")
            os.fsync(private)
            _exclusive(parent, stage.name, destination.name)
            os.fsync(parent)
        report("published")
    return destination / pack.FIRST


def main():
    """Import a local candidate without activating a service or changing defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "ngram", "delta", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        install(**vars(args), report=lambda event: print(event, flush=True))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"IQ1 import failed: {exc}\n")


if __name__ == "__main__":
    main()
