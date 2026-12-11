"""Build a local, derived Q4 shard cache without modifying the source checkpoint."""

import hashlib
import json
import os
import struct
import tempfile
import time
from pathlib import Path


def prepare(source, cache, names):
    """Write aligned raw tensor ranges and a content fingerprint for every shard."""
    cache.mkdir(mode=0o700)
    records = {}
    for name in sorted(names):
        if Path(name).name != name:
            raise ValueError("Invalid weight shard basename")
        started = time.monotonic()
        with (source / name).open("rb") as src:
            (length,) = struct.unpack("<Q", src.read(8))
            if not 0 < length <= 100_000_000:
                raise ValueError("Invalid safetensors header length")
            header = json.loads(src.read(length))
            ranges = sorted(
                v["data_offsets"]
                for k, v in header.items()
                if k != "__metadata__"
            )
            written = 0
            cursor = 0
            hashed = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
                tmp = Path(out.name)
                try:
                    for start, end in ranges:
                        if start != cursor or end < start:
                            raise ValueError("Invalid tensor extent")
                        cursor = end
                        padding = bytes((-written) % 16)
                        out.write(padding)
                        hashed.update(padding)
                        written += len(padding)
                        remain = end - start
                        while remain:
                            chunk = src.read(min(remain, 4 << 20))
                            if not chunk:
                                raise ValueError("Truncated source tensor")
                            out.write(chunk)
                            hashed.update(chunk)
                            written += len(chunk)
                            remain -= len(chunk)
                    if src.read(1):
                        raise ValueError("Unexpected bytes after final tensor")
                    out.flush()
                    os.fsync(out.fileno())
                    os.fchmod(out.fileno(), 0o400)
                    tmp.replace(cache / name)
                finally:
                    tmp.unlink(missing_ok=True)
        records[name] = dict(
            bytes=written,
            logical_bytes=cursor,
            sha256=hashed.hexdigest(),
            prepare_s=time.monotonic() - started,
        )
    return records
