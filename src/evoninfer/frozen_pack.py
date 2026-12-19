"""Offline, bounded reconstruction of the frozen IQ1 expert shard."""

import ctypes
import hashlib
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

MAGIC = b"EVONIQ1\x01"
RECORD = struct.Struct("<BQQ")
COPY, INSERT, SCALES = 1, 2, 3
BLOCK = 50
CHUNK = BLOCK * 16384
BASE = (
    9752076384,
    "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee",
)
NGRAM = (
    11520258240,
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)
EXPERT = (
    10131267680,
    "8bafb60f164c7da5b4e65df029e2c443fbf173764769bf9d6d43f5e8fbf6d934",
)
DELTA = (
    1610067542,
    "30ee30892ed3b6f7f905b5781d8e1e34bbf2ea9d8f3e9199614ff2c0aea05d3a",
)
FIRST = "evon-00001-of-00002.gguf"
SECOND = "evon-00002-of-00002.gguf"


def _read(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("Truncated IQ1 pack or shard.")
    return data


def reconstruct(base, delta, output, expected):
    """Only bounded reads and sequential output. The delta cannot name files."""
    if _read(delta, len(MAGIC)) != MAGIC:
        raise ValueError("Unsupported IQ1 pack.")
    size, digest = expected
    remaining = size
    hasher = hashlib.sha256()
    records = 0
    while remaining:
        kind, offset, length = RECORD.unpack(_read(delta, RECORD.size))
        records += 1
        if (
            records > 8192
            or not 0 < length <= remaining
            or kind not in (COPY, INSERT, SCALES)
            or (kind == INSERT and offset)
            or (kind == SCALES and length % BLOCK)
            or (kind != INSERT and offset + length > BASE[0])
        ):
            raise ValueError("Invalid IQ1 reconstruction range.")
        if kind != INSERT:
            base.seek(offset)
        remaining -= length
        while length:
            count = min(CHUNK, length)
            data = _read(delta if kind == INSERT else base, count)
            if kind == SCALES:
                data = bytearray(data)
                scales = _read(delta, count // BLOCK * 2)
                data[0::BLOCK] = scales[::2]
                data[1::BLOCK] = scales[1::2]
            if output.write(data) != count:
                raise OSError("Incomplete IQ1 write.")
            hasher.update(data)
            length -= count
    if delta.read(1) or hasher.hexdigest() != digest:
        raise ValueError("IQ1 expert integrity check failed.")


def verify(path, expected):
    """Reject partial or substituted inputs before publishing a model pair."""
    with path.open("rb") as stream:
        if (
            os.fstat(stream.fileno()).st_size != expected[0]
            or hashlib.file_digest(stream, "sha256").hexdigest() != expected[1]
        ):
            raise ValueError(f"Unexpected IQ1 content in {path.name}.")


def clone_table(source, dest):
    """Use a private copy-on-write inode. A changed pack cannot damage the base."""
    if sys.platform != "darwin":
        shutil.copyfile(source, dest)
        return
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    clone.restype = ctypes.c_int
    if clone(os.fsencode(source.resolve(strict=True)), os.fsencode(dest), 0):
        error = ctypes.get_errno()
        raise OSError(
            error, "Use the same APFS volume for IQ1 and its n-gram table."
        )


def install(base, ngram, delta, destination):
    """Publish both shards together. Keep the original model available for rollback."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < EXPERT[0] + (256 << 20):
        raise OSError(
            "Free at least 10 GiB on the model volume before importing IQ1."
        )
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        stage = Path(folder)
        verify(delta, DELTA)
        clone_table(ngram, stage / SECOND)
        verify(stage / SECOND, NGRAM)
        verify(base, BASE)
        with (
            base.open("rb") as source,
            delta.open("rb") as patch,
            (stage / FIRST).open("xb") as output,
        ):
            reconstruct(source, patch, output, EXPERT)
            output.flush()
            os.fsync(output.fileno())
        stage.rename(destination)
    return destination / FIRST
