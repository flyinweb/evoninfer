"""Measure the first offline verification separately from model inference."""

import sys
import tempfile
import time
from pathlib import Path

from perf_journal import ROOT, save

from evoninfer import hardware, memory, model_files
from evoninfer.store import Store

VARIANT = "GGUF UD-IQ1_S"
KEY = "setup_file_receipts"


def serial(store):
    """Reproduce the original two-shard loop with a write after each hash."""
    receipts = store.setting(KEY, {})
    pack = model_files.inventory(VARIANT, receipts)
    folder = Path(pack["directory"])
    for item in pack["files"]:
        if Path(item["source"]) != folder / item["path"]:
            raise ValueError("Missing local model")
    for item in pack["files"]:
        if not item["verified"]:
            receipts[item["digest"]] = model_files.verify_file(
                folder / item["path"], item, lambda: None
            )
            store.set(KEY, receipts)
    return folder


def paired(store):
    """Use the serving implementation without launching a model."""
    return model_files.verified_local_snapshot(store, VARIANT)


def run(output):
    """Start with a new database per arm, then check verified resolution again."""
    pack = model_files.inventory(VARIANT, {})
    files = pack["files"]
    expected = {
        item["digest"]: model_files._signature(Path(item["source"]))
        for item in files
    }
    if (
        output.exists()
        or len(files) != 2
        or any(
            not (ROOT / f".build/mixed/base{i}.gguf").samefile(item["source"])
            for i, item in enumerate(files, start=1)
        )
    ):
        raise ValueError("Unexpected inputs")
    data = dict(host=hardware.identity(), digests=list(expected), runs=[])
    for verify in (serial, paired, paired, serial):
        with tempfile.TemporaryDirectory() as root:
            store = Store(Path(root) / "test.db")
            row = dict(arm=verify.__name__)
            data["runs"].append(row)
            for phase in ("fresh_s", "receipt_s"):
                save(output, data)
                if memory.pressure() != 1:
                    raise ValueError("Memory pressure")
                start = time.perf_counter()
                folder = verify(store)
                row[phase] = time.perf_counter() - start
                if (
                    folder != Path(pack["directory"])
                    or store.setting(KEY) != expected
                    or memory.pressure() != 1
                ):
                    raise ValueError(
                        "Incorrect verification or memory pressure"
                    )
                save(output, data)
            print(row, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
