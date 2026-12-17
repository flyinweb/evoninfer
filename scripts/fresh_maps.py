"""Measure Darwin file residency on a private clone of a verified snapshot."""

import ctypes
import mmap
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def file_identity(path):
    """Detect replacement or modification across verification and cloning."""
    info = path.stat()
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def resident_pages(path):
    """Use a temporary mapping without touching a byte of its contents."""
    libc = ctypes.CDLL(None, use_errno=True)
    check = libc.mincore
    check.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    check.restype = ctypes.c_int
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as view,
    ):
        page = mmap.PAGESIZE
        pages = (len(view) + page - 1) // page
        status = ctypes.create_string_buffer(pages)
        address = ctypes.addressof(ctypes.c_char.from_buffer(view))
        if check(address, len(view), status):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return pages, sum(byte & 1 for byte in status.raw)


@contextmanager
def fresh_maps(files, verified):
    """Clone each shard on the same volume without reading or purging the source."""
    if sys.platform != "darwin":
        raise RuntimeError("Fresh map trials require macOS clonefile")
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    clone.restype = ctypes.c_int
    with tempfile.TemporaryDirectory(
        dir=files[0].parent, prefix=".evon-trial-"
    ) as tmp:
        copies = []
        for path in files:
            dest = Path(tmp) / path.name
            if file_identity(path) != verified[path]:
                raise ValueError("Shard changed after checksum")
            if clone(os.fsencode(path), os.fsencode(dest), 0):
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            if (
                file_identity(path) != verified[path]
                or dest.stat().st_size != verified[path][2]
                or dest.samefile(path)
            ):
                raise ValueError("Cloned shard failed identity checks")
            copies.append(dest)
        yield copies


def residency(files):
    """Sum per-file page counts. These observations are not disk byte counters."""
    samples = [resident_pages(path) for path in files]
    return dict(
        page_bytes=mmap.PAGESIZE,
        pages=sum(p for p, _ in samples),
        resident=sum(r for _, r in samples),
    )
