"""Compare connection limits on identical missing ranges of the public DFlash2 weights."""

import argparse
import os
import tempfile
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from perf_journal import save, utc

from evoninfer import hardware, model_files, model_transfer

ORDER = (1, 4, 4, 1)
BLOCKS = (1, 4, 7, 10)
TAIL_BYTES = 16 << 20


def stage_partial(tmp, source, entry, holes, missing):
    """Write only bytes that would already exist at the chosen resume checkpoints."""
    size = entry["size"]
    ranges = model_transfer._Ranges(tmp, entry, None)
    gaps = []
    try:
        with source.open("rb") as original:
            for index, start in enumerate(range(0, size, ranges.span)):
                length = min(size - start, ranges.span)
                have = length - missing if index in holes else length
                if have < 0:
                    raise ValueError("The planned gap is larger than its range")
                if have < length:
                    gaps.append([start + have, start + length])
                original.seek(start)
                pos = 0
                while pos < have:
                    data = original.read(min(4 << 20, have - pos))
                    if not data or os.pwrite(
                        ranges.fd, data, start + pos
                    ) != len(data):
                        raise OSError(
                            "Could not create the partial-file fixture"
                        )
                    pos += len(data)
                ranges.offsets[index] = have
            os.fsync(ranges.fd)
            ranges._save()
    finally:
        os.close(ranges.fd)
    if len(gaps) != len(holes) or model_transfer.saved_bytes(
        tmp, entry
    ) != size - missing * len(holes):
        raise ValueError("Partial-file geometry differs from the plan")
    return gaps


def measure_arm(result, url, entry, source, tmp):
    """Time the production resume path and independently check the complete digest."""
    workers = result["workers"]
    result["missing_intervals"] = stage_partial(
        tmp, source, entry, BLOCKS, TAIL_BYTES
    )
    received = 0
    lock = threading.Lock()

    def progress(count):
        nonlocal received
        with lock:
            received += count

    start = time.monotonic()
    try:
        with ThreadPoolExecutor(workers) as pool:
            path = model_transfer.download(
                pool, workers, url, tmp, entry, lambda: None, progress
            )
        fetched = time.monotonic()
        result["transfer_s"] = fetched - start
        model_files.verify_file(path, entry, lambda: None)
        result["verification_s"] = time.monotonic() - fetched
        result["verified_digest"] = entry["digest"]
        if received != len(BLOCKS) * TAIL_BYTES:
            raise ValueError(
                "Received body bytes differ from the frozen missing ranges"
            )
        result["status"] = "complete"
    finally:
        result["payload_bytes"] = received
        result["elapsed_s"] = time.monotonic() - start


def main():
    """Run all preregistered arms, retaining failures and excluding fixture I/O from timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    spec = model_files.catalog()["DFlash2"]
    entry = next(f for f in spec["files"] if f["path"] == "model.safetensors")
    source = args.draft / entry["path"]
    endpoint = "https://huggingface.co"
    os.environ.update(HF_ENDPOINT=endpoint, HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    url = f"{endpoint}/{spec['repository']}/resolve/{spec['revision']}/{entry['path']}"
    report = dict(
        schema=1,
        status="started",
        started_at=utc(),
        hardware=hardware.identity(),
        revision=spec["revision"],
        file=entry,
        source=url,
        anonymous=True,
        arms=[],
    )
    save(args.output, report)
    model_files.verify_file(source, entry, lambda: None)
    if model_transfer.SPAN != 64 << 20:
        raise ValueError("The production range width changed")
    for workers in ORDER:
        arm = dict(workers=workers, started_at=utc(), status="started")
        report["arms"].append(arm)
        save(args.output, report)
        try:
            with tempfile.TemporaryDirectory(
                prefix="evon-resume-ab-"
            ) as private:
                measure_arm(arm, url, entry, source, Path(private) / "staging")
        except (OSError, ValueError) as error:
            arm["status"] = "failed"
            arm["error"] = type(error).__name__
            cause = error.__cause__
            if isinstance(cause, urllib.error.HTTPError):
                arm["http_status"] = cause.code
        arm["ended_at"] = utc()
        save(args.output, report)
        print(
            f"{workers} connections: {arm['status']}, {arm.get('payload_bytes', 0)} bytes in {arm.get('transfer_s')} seconds",
            flush=True,
        )
    passed = all(arm["status"] == "complete" for arm in report["arms"])
    report.update(status="complete" if passed else "failed", ended_at=utc())
    save(args.output, report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
