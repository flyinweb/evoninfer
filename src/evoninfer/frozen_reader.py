"""Verify installed IQ1 bytes and a new Mac reader's mappings before admission."""

import fcntl
import hashlib
import os
import stat
import subprocess
from contextlib import ExitStack
from pathlib import Path

from evoninfer import frozen_import as installer
from evoninfer import frozen_pack as pack


def _mapped(pid):
    """Ask for mappings only. Never collect paths, arguments or other processes."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("Expected a live IQ1 reader.")
    result = subprocess.run(
        [
            "/usr/sbin/lsof",
            "-nP",
            "-a",
            "-p",
            str(pid),
            "-d",
            "txt",
            "-F0pDift",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=5,
    )
    header, *lines = result.stdout.splitlines()
    if header != f"p{pid}".encode() + b"\0":
        raise ValueError("Unexpected IQ1 reader identity.")
    mappings = set()
    for line in lines:
        fields = {item[:1]: item[1:] for item in line.split(b"\0") if item}
        if fields.get(b"f") == b"txt" and fields.get(b"t") == b"REG":
            if b"D" in fields and b"i" in fields:
                mappings.add((int(fields[b"D"], 16), int(fields[b"i"])))
    return mappings


def _stamp(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _open(stack, directory, name, size):
    fd = os.open(
        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
    )
    stack.callback(os.close, fd)
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != os.getuid()
        or info.st_size != size
    ):
        raise ValueError("Unexpected IQ1 installation file.")
    return fd, _stamp(info)


def start(destination, factory):
    """Return a ready private worker or close it before any request is admitted.

    The factory takes the first GGUF path and owns constructor failure cleanup.
    The caller owns an admitted worker. Repeat the checks after every restart.
    """
    path = Path(destination).absolute()
    manifest = installer._manifest(path.name)
    with ExitStack() as stack:
        parent = stack.enter_context(installer._directory(path.parent))
        fcntl.flock(parent, fcntl.LOCK_SH | fcntl.LOCK_NB)
        folder = stack.enter_context(installer._directory(path))
        info = os.fstat(folder)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Expected a private IQ1 installation.")
        marker = installer.MARKER
        files = {marker: _open(stack, folder, marker, len(manifest))}
        if os.pread(files[marker][0], len(manifest), 0) != manifest:
            raise ValueError("Invalid IQ1 installation manifest.")
        for name, (size, digest) in (
            (pack.FIRST, pack.EXPERT),
            (pack.SECOND, pack.NGRAM),
        ):
            fd, stamp = _open(stack, folder, name, size)
            files[name] = (fd, stamp)
            with os.fdopen(fd, "rb", closefd=False) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(
                        "IQ1 verification failed. Reinstall the model in a new folder."
                    )

        def unchanged():
            if (
                not os.path.samestat(os.fstat(parent), path.parent.lstat())
                or _stamp(path.lstat()) != _stamp(info)
                or set(os.listdir(folder)) != set(files)
                or any(
                    _stamp(os.fstat(fd)) != stamp
                    or _stamp((path / name).lstat()) != stamp
                    for name, (fd, stamp) in files.items()
                )
            ):
                raise OSError("IQ1 installation changed during reader startup.")

        unchanged()
        worker = factory(path / pack.FIRST)
        try:
            worker.ready()
            process = worker.process
            if process.poll() is not None:
                raise OSError("IQ1 reader stopped during startup.")
            required = {
                files[name][1][:2] for name in (pack.FIRST, pack.SECOND)
            }
            if not required.issubset(_mapped(process.pid)):
                raise OSError("IQ1 reader did not map both verified shards.")
            unchanged()
            if process.poll() is not None:
                raise OSError("IQ1 reader stopped during verification.")
            return worker
        except BaseException:
            worker.close()
            raise
