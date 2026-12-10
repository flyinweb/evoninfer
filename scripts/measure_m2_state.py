"""Fingerprint live Qwen state and logits on matched rollback replays."""

import argparse
import hashlib
import json
import mmap
import os
import struct
from pathlib import Path

from desktop_download import digest
from experiments.joint_verify import oracle
from perf_journal import save

from evoninfer import hardware


def capture(worker, home, seq):
    """Hash each serialized live target tensor without retaining its raw contents."""
    path = Path(home) / "state.kv"
    worker.request(
        dict(
            id=seq,
            tokens=[],
            max_tokens=0,
            reset=False,
            kv_out=str(path),
            kv_dtype="f32",
        )
    )
    tensors = {}
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        if data[:8] != b"NANOKV01":
            raise ValueError("Unexpected state format")
        version, _, position, count, model, meta = struct.unpack_from(
            "<6I", data, 8
        )
        if version != 1:
            raise ValueError("Unsupported state directory")
        cursor = 64 + ((model + 7) // 8) * 8 + ((meta + 7) // 8) * 8
        for _ in range(count):
            name_len, _, _, _, _, rows, offset, size = struct.unpack_from(
                "<6I2Q", data, cursor
            )
            cursor += 40
            name = data[cursor : cursor + name_len].decode()
            cursor += ((name_len + 7) // 8) * 8
            if name in tensors or offset + size > len(data):
                raise ValueError("Invalid target state extent")
            tensors[name] = dict(
                rows=rows,
                bytes=size,
                sha256=hashlib.sha256(
                    memoryview(data)[offset : offset + size]
                ).hexdigest(),
            )
    draft_path = path.with_suffix(".kv.df2")
    result = dict(
        position=position,
        target=tensors,
        draft_physical_sha256=digest(draft_path),
    )
    path.unlink()
    draft_path.unlink()
    return result


def main():
    """Replay both workers in reversed order on the reference Mac."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = Path(os.environ["EVON_BASE_BUILD"])
    joint = Path(os.environ["EVON_JOINT_BUILD"])
    reference = json.loads(
        Path(
            "docs/evidence/m2max-candidate-release-source-timing.json"
        ).read_bytes()
    )
    if (
        hardware.identity() != reference["hardware"]
        or digest(base / "native/bin/nano") != reference["native_sha256"]
    ):
        raise ValueError("Reference Mac or native worker changed")
    report = dict(hardware=hardware.identity())
    oracle(
        base,
        joint,
        Path(os.environ["EVON_BASE_BUNDLE"]),
        joint / "bundle",
        report,
        lambda: save(args.output, report),
        diagnostic=capture,
    )


if __name__ == "__main__":
    main()
