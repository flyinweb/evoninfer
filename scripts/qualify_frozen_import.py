"""AX-04/08. Kill only private IQ1 importer children and verify full recovery."""

import errno
import fcntl
import json
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import frozen_import as imp
from evoninfer import frozen_pack as pack
from evoninfer import hardware, memory

MODEL = (
    Path.home()
    / ".evoninfer/models/snapshots/unsloth/Qwen4-35B-A3B-GGUF/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ1_S"
)
BASE = MODEL / "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
TABLE = MODEL / "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
DELTA = ROOT / ".build/release08/iq1.evondelta"
MODES = ("legacy", "partial", "complete", "publish", "repeat")


def worker(mode, dest):
    """Do not touch any installed model, service, or user configuration."""
    if mode == "legacy":
        pack.install(BASE, TABLE, DELTA, dest)
        return

    def event(name):
        print(name, flush=True)
        if mode == "complete" and name == "expert_verified":
            # Hold the verified checkpoint before publication for a real SIGKILL.
            time.sleep(120)

    imp.install(BASE, TABLE, DELTA, dest, report=event)


def trial(mode, dest):
    """Observe disk state outside the child, interrupting only this process."""
    stage = imp._pending(dest)
    cmd = [sys.executable, __file__, "--worker", mode, str(dest)]
    events = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            contended = False
            if mode in ("legacy", "partial", "complete"):
                deadline = time.monotonic() + 240
                while proc.poll() is None and time.monotonic() < deadline:
                    require(memory.pressure() == 1, "Elevated memory pressure")
                    if mode == "legacy":
                        files = list(dest.parent.glob("*/" + pack.FIRST))
                        if files:
                            stage = files[0].parent
                    first = stage / pack.FIRST
                    if not first.is_file() or first.stat().st_size < 1 << 20:
                        time.sleep(0.035)
                        continue
                    if mode == "complete":
                        break
                    require(
                        first.stat().st_size < pack.EXPERT[0],
                        "Missed partial write",
                    )
                    if mode == "partial":
                        with imp._directory(dest.parent) as parent:
                            try:
                                fcntl.flock(
                                    parent,
                                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                                )
                            except BlockingIOError as exc:
                                contended = exc.errno in (
                                    errno.EAGAIN,
                                    errno.EACCES,
                                )
                    break
                require(
                    proc.poll() is None and time.monotonic() < deadline,
                    "No checkpoint",
                )
                if mode == "complete":
                    with selectors.DefaultSelector() as selector:
                        selector.register(proc.stdout, selectors.EVENT_READ)
                        for expected in ("table_reused", "expert_verified"):
                            require(
                                selector.select(90),
                                "Missing verified checkpoint",
                            )
                            events.append(proc.stdout.readline().strip())
                            require(
                                events[-1] == expected,
                                "Unexpected checkpoint event",
                            )
                proc.kill()
            output, _ = proc.communicate(timeout=180)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    events.extend(output.splitlines())
    folder = dest if dest.exists() else stage
    first = folder / pack.FIRST
    table = folder / pack.SECOND
    return dict(
        mode=mode,
        exit=proc.returncode,
        events=events,
        visible=dest.exists(),
        checkpoint=stage.exists(),
        entries=sorted(p.name for p in folder.iterdir()),
        parent_entries=len(list(dest.parent.iterdir())),
        expert_bytes=first.stat().st_size,
        table_bytes=table.stat().st_size,
        table_private=not table.samefile(TABLE),
        writer_blocked=contended,
        identity=[
            [p.stat().st_ino, p.stat().st_mtime_ns] for p in (table, first)
        ],
    )


def grade(rows):
    """Require complete fault coverage, intact clones and no duplicate build."""
    require(
        [row["mode"] for row in rows] == list(MODES), "Missing import phase"
    )
    for i, row in enumerate(rows):
        expected = [pack.FIRST, pack.SECOND] + ([imp.MARKER] if i else [])
        require(
            row["exit"] == (-signal.SIGKILL if i < 3 else 0)
            and row["visible"] is (i >= 3)
            and row["checkpoint"] is (i < 3)
            and row["parent_entries"] == 1
            and row["entries"] == sorted(expected)
            and row["table_private"]
            and row["table_bytes"] == pack.NGRAM[0]
            and (
                1 << 20 <= row["expert_bytes"] < pack.EXPERT[0]
                if i < 2
                else row["expert_bytes"] == pack.EXPERT[0]
            )
            and row["writer_blocked"] is (i == 1),
            "Fault or publication mismatch",
        )
    require(
        [r["events"] for r in rows]
        == [
            [],
            ["table_verified"],
            ["table_reused", "expert_verified"],
            ["table_reused", "expert_reused", "published"],
            ["already_verified"],
        ]
        and all(
            row["identity"][0] == rows[1]["identity"][0] for row in rows[2:]
        )
        and all(row["identity"] == rows[2]["identity"] for row in rows[3:]),
        "Rebuilt or incomplete checkpoint",
    )
    return dict(
        interruptions=3,
        partial_expert_rebuilt=True,
        verified_shards_reused=2,
        concurrent_writer_blocked=True,
        publication_count=1,
        final_pair_verified=True,
        product_qualified=False,
    )


def run(path):
    """Use read-only local inputs and isolate outputs on the build volume."""
    require(
        not path.exists()
        and sys.platform == "darwin"
        and memory.pressure() == 1,
        "Host or output mismatch",
    )
    data = dict(host=hardware.identity(), rows=[])
    save(path, data)
    with tempfile.TemporaryDirectory(dir=DELTA.parent) as root:
        for arm in ("control", "candidate"):
            (Path(root) / arm).mkdir()
        for mode in MODES:
            require(memory.pressure() == 1, "Elevated memory pressure")
            dest = (
                Path(root)
                / ("control" if mode == "legacy" else "candidate")
                / "model"
            )
            row = trial(mode, dest)
            data["rows"].append(row)
            save(path, data)
            print(
                mode,
                row["exit"],
                row["expert_bytes"],
                row["events"],
                flush=True,
            )
        data["digests"] = {
            key: sha(dest / name)
            for key, name in (("expert", pack.FIRST), ("ngram", pack.SECOND))
        }
        save(path, data)
        grade(data["rows"])
        require(
            data["digests"]
            == {"expert": pack.EXPERT[1], "ngram": pack.NGRAM[1]},
            "Published content changed",
        )


def audit(attempt):
    """Regrade the archived result without requiring either source shard."""
    folder = attempt.parents[1]
    plan = read_plan(folder)
    state, digest = read_receipt(attempt, plan, sha(folder / "plan.json"))
    receipt = load(attempt / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(attempt / "cases.json")
    require(
        state == "complete"
        and digest
        and plan["workload"] == "mac16-frozen-import-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/qualify_frozen_import.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and data["host"] == receipt["hardware"]
        and hashes["driver"] == sha(Path(__file__))
        and hashes["installer"] == sha(Path(imp.__file__))
        and hashes["codec"] == sha(Path(pack.__file__))
        and hashes["base"] == pack.BASE[1]
        and hashes["delta"] == pack.DELTA[1]
        and hashes["table"] == pack.NGRAM[1]
        and data["digests"]
        == {"expert": pack.EXPERT[1], "ngram": pack.NGRAM[1]}
        and all(
            sha(ROOT / plan["inputs"][k]) == hashes[k]
            for k in ("frozen_receipt", "guarded_receipt", "recipe")
        ),
        "Unbound import",
    )
    for key in ("frozen_receipt", "guarded_receipt"):
        source = load(ROOT / plan["inputs"][key])
        require(
            source["status"] == "complete"
            and source["inputs_sha256"]["pack"] == data["digests"]["expert"]
            and source["inputs_sha256"]["ngram"] == data["digests"]["ngram"],
            "Unmatched model inputs",
        )
    return grade(data["rows"])


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
