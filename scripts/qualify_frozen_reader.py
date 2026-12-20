"""AX-04/08. Exercise real, isolated Metal reader admission and rollback."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import qualify_frozen_import as source
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import (
    frozen_import,
    frozen_reader,
    hardware,
    memory,
)
from evoninfer import (
    frozen_pack as pack,
)
from evoninfer import paged_model as pm
from evoninfer.engine import gguf

LIMIT = 12 << 30
BINARY = ROOT / ".build/release08/guarded/llama/llama-server"


def trial(dest, mode, row):
    """Open the real two-shard model without publishing any API or doing inference."""
    spec = pm.Reader(
        pm.VARIANT,
        True,
        64,
        2048,
        physical_bytes=16 << 30,
        prefill=pm.COLD_MODE,
    )
    backend = gguf.GgufBackend(
        str(BINARY),
        str(dest / pack.FIRST),
        dict(context=32768, slots=1, max_tokens=4096, effort="low"),
        LIMIT,
        spec,
    )
    backend.active = True
    guard = memory.MemoryGuard(backend, LIMIT)
    row.update(mode=mode, spawned=False, ready=False, admitted=False)
    second = dest / pack.SECOND
    spare = dest.parent / "spare"
    replaced = False

    def create(first):
        nonlocal replaced
        require(
            mode != "corrupt" and first == dest / pack.FIRST, "Unexpected spawn"
        )
        if mode == "substitution":
            second.rename(spare)
            replaced = True
            pack.clone_table(spare, second)
            row["different_inode"] = not second.samefile(spare)
        with patch.dict(os.environ, EVON_FROZEN_MMA="iq1-expert-v1"):
            worker = gguf.Worker(
                str(BINARY),
                str(first),
                32768,
                spec,
                compact=backend.compact,
                join_tail=backend.join_tail,
                snapshots=True,
                limit=LIMIT,
            )
        backend.native = worker
        row["spawned"] = True
        ready = worker.ready

        def observe():
            ready()
            row["ready"] = True
            guard.sample()
            actual = frozen_reader._mapped(worker.process.pid)
            row["mapped"] = [
                (p.stat().st_dev, p.stat().st_ino) in actual
                for p in [first, second]
            ]
            if replaced:
                row["mapped_original_table"] = (
                    spare.stat().st_dev,
                    spare.stat().st_ino,
                ) in actual

        worker.ready = observe
        return worker

    try:
        if mode == "corrupt":
            second.rename(spare)
            replaced = True
            pack.clone_table(spare, second)
            with second.open("r+b") as stream:
                byte = stream.read(1)
                stream.seek(0)
                stream.write(bytes([byte[0] ^ 1]))
            row["unchanged_length"] = second.stat().st_size == pack.NGRAM[0]
        try:
            worker = frozen_reader.start(dest, create)
        except ValueError as exc:
            if mode != "corrupt" or not str(exc).startswith(
                "IQ1 verification failed."
            ):
                raise
            row["rejected"] = "digest"
        except OSError as exc:
            if (
                mode != "substitution"
                or str(exc) != "IQ1 reader did not map both verified shards."
            ):
                raise
            row["rejected"] = "mapping"
        else:
            row["admitted"] = True
            worker.close()
    finally:
        guard.close()
        row["guard"] = guard.snapshot()
        if backend.native:
            child = backend.native
            row["reaped"] = (
                child.process.poll() is not None
                and child.watcher.poll() is not None
            )
            row["socket_removed"] = not Path(child.socket).exists()
            if not row["reaped"]:
                child.close()
        if replaced:
            spare.replace(second)
        row["pressure"] = memory.pressure()


def grade(data):
    """Require real rejection, teardown and clean recovery under the guard."""
    rows = data["rows"]
    require(
        [r["mode"] for r in rows] == ["corrupt", "substitution", "restore"],
        "Missing arm",
    )
    corrupt, swap, restore = rows
    require(
        not corrupt["spawned"]
        and not corrupt["ready"]
        and not corrupt["admitted"]
        and corrupt["unchanged_length"]
        and corrupt["rejected"] == "digest",
        "Damaged pair accepted",
    )
    require(
        swap["different_inode"]
        and not swap["mapped_original_table"]
        and swap["rejected"] == "mapping"
        and not swap["admitted"]
        and restore["admitted"]
        and "rejected" not in restore,
        "Invalid mapping or recovery",
    )
    for row in rows:
        guard = row["guard"]
        require(
            row["pressure"] == 1
            and not guard["blocked"]
            and guard["peak_bytes"] <= guard["limit_bytes"] == LIMIT,
            "Guard failed",
        )
        if row != corrupt:
            require(
                row["spawned"]
                and row["ready"]
                and row["mapped"] == [True, True]
                and row["reaped"]
                and row["socket_removed"]
                and guard["peak_bytes"] > 0,
                "Missing worker evidence",
            )
    require(
        data["events"] == ["table_verified", "expert_verified", "published"],
        "Incomplete import",
    )
    return dict(
        digest_rejected_before_spawn=True,
        substitution_rejected_after_health=True,
        recovered=True,
        readers_reaped=2,
        product_qualified=False,
    )


def run(path):
    """Install disposable inputs and replace only private, copy-on-write files."""
    host = hardware.identity()
    require(
        not path.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and memory.pressure() == 1,
        "Host mismatch",
    )
    data = dict(host=host, rows=[], events=[])
    save(path, data)
    try:
        with tempfile.TemporaryDirectory(dir=source.DELTA.parent) as tmp:
            dest = Path(tmp) / "candidate"
            frozen_import.install(
                source.BASE,
                source.TABLE,
                source.DELTA,
                dest,
                report=data["events"].append,
            )
            for mode in ("corrupt", "substitution", "restore"):
                require(memory.pressure() == 1, "Pressure elevated")
                row = {}
                data["rows"].append(row)
                trial(dest, mode, row)
                save(path, data)
                print(mode, row["admitted"], flush=True)
                require(
                    not row["guard"]["blocked"] and row["pressure"] == 1,
                    "Guard failed",
                )
            grade(data)
    finally:
        save(path, data)


def audit(path):
    """Bind both model inputs and the guarded runtime to previous reviews."""
    folder = path.parents[1]
    plan = read_plan(folder)
    state, digest = read_receipt(path, plan, sha(folder / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    require(
        state == "complete"
        and digest
        and plan["workload"] == "mac16-frozen-reader-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/qualify_frozen_reader.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and data["host"] == receipt["hardware"]
        and hashes["reader_driver"] == sha(Path(__file__))
        and hashes["admission"] == sha(Path(frozen_reader.__file__))
        and all(
            sha(ROOT / v) == hashes[k]
            for k, v in plan["inputs"].items()
            if not v.startswith((".build/", "$"))
        ),
        "Unbound reader",
    )
    prior = load(ROOT / plan["inputs"]["import_receipt"])["inputs_sha256"]
    guarded = load(ROOT / plan["inputs"]["guarded_receipt"])["inputs_sha256"]
    require(
        all(hashes[k] == v for k, v in prior.items())
        and all(
            guarded[k] == hashes[k]
            for k, v in plan["inputs"].items()
            if v.startswith(".build/release08/guarded/llama/")
        )
        and guarded["pack"] == pack.EXPERT[1]
        and guarded["ngram"] == pack.NGRAM[1],
        "Unmatched model or reader",
    )
    return grade(data)


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
