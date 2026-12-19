"""Prepare a deterministic, offline IQ1 delta from already verified local weights."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from evoninfer import frozen_pack as pack

RECIPE = (
    Path(__file__).resolve().parents[1]
    / "docs/performance/experiments/mac16-mixed-expert/recipe.json"
)


def build(base, expert, dest):
    """The GGUF parser is a build dependency only. No donor files at install time."""
    from gguf import GGUFReader

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    pack.verify(base, pack.BASE)
    pack.verify(expert, pack.EXPERT)
    recipe = json.loads(RECIPE.read_text())
    before, after = GGUFReader(base), GGUFReader(expert)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "delta"
        with path.open("xb") as out, expert.open("rb") as source:
            out.write(pack.MAGIC)

            def record(kind, offset, length):
                if not length:
                    return
                out.write(pack.RECORD.pack(kind, offset, length))
                while length:
                    count = min(pack.CHUNK, length)
                    if kind == pack.COPY:
                        source.seek(count, 1)
                    else:
                        data = pack._read(source, count)
                        if kind == pack.INSERT:
                            out.write(data)
                        else:
                            scales = bytearray(count // pack.BLOCK * 2)
                            scales[::2] = data[0 :: pack.BLOCK]
                            scales[1::2] = data[1 :: pack.BLOCK]
                            out.write(scales)
                    length -= count

            for old, new in zip(before.tensors, after.tensors, strict=True):
                if old.name != new.name or new.data_offset < source.tell():
                    raise ValueError("Unexpected tensor order.")
                record(pack.INSERT, 0, new.data_offset - source.tell())
                if new.name in recipe["promoted"]:
                    record(pack.INSERT, 0, new.n_bytes)
                    continue
                if old.n_bytes != new.n_bytes:
                    raise ValueError("Unexpected tensor size.")
                pos = 0
                for index in sorted(
                    recipe["refits"].get(new.name, {}).get("ids", [])
                ):
                    start = index * 4096 * pack.BLOCK
                    record(pack.COPY, old.data_offset + pos, start - pos)
                    record(
                        pack.SCALES, old.data_offset + start, 4096 * pack.BLOCK
                    )
                    pos = start + 4096 * pack.BLOCK
                record(pack.COPY, old.data_offset + pos, new.n_bytes - pos)
            if source.tell() != pack.EXPERT[0]:
                raise ValueError("Incomplete expert tensor map.")
        pack.verify(path, pack.DELTA)
        os.link(path, dest)
    with dest.open("rb") as stream:
        print(
            dest.stat().st_size,
            hashlib.file_digest(stream, "sha256").hexdigest(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.base, args.expert, args.destination)
