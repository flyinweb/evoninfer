"""AX-03. Trace bulk Metal intervals and reader IO on uncached action requests."""

import base64
import ctypes as c
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from unittest.mock import patch

import measure_guarded_mma as guarded
from build_mma_timeline import FOLDER
from check_agent_32k import require

from evoninfer import memory


class IOUsage(memory.Usage):
    """Darwin rusage_info_v2 adds six child counters and two byte counters."""

    _fields_ = [
        ("children", c.c_uint64 * 6),
        ("read_bytes", c.c_uint64),
        ("written_bytes", c.c_uint64),
    ]


def counters(pid):
    """Take a single kernel sample of the isolated reader, never system-wide IO."""
    stats = IOUsage()
    require(
        memory._reader()(pid, 2, c.byref(stats)) == 0 and stats.started,
        "Missing reader counters",
    )
    return stats


def reader_pid():
    """Only accept the server grandchild belonging to this journal process."""
    rows = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,comm="], text=True
    )
    tree = [row.split(None, 2) for row in rows.splitlines() if row.strip()]
    children = {pid for pid, parent, _ in tree if parent == str(os.getpid())}
    (pid,) = [
        pid
        for pid, parent, cmd in tree
        if parent in children and cmd.endswith("/llama-server")
    ]
    return int(pid)


def run(output):
    """Leave polling and trace encoding outside the API wall timer."""
    study = guarded.warm.study.study
    original = study.ask
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "buffers"
        trace.touch(mode=0o600)

        def measured(client, body, row):
            if row.get("step") != "action":
                return original(client, body, row)
            pid = reader_pid()
            start = trace.stat().st_size
            before = counters(pid)
            try:
                return original(client, body, row)
            finally:
                after = counters(pid)
                require(before.started == after.started, "Reader restarted")
                with trace.open("rb") as handle:
                    handle.seek(start)
                    raw = handle.read((16 << 20) + 1)
                row["io"] = {
                    field: getattr(after, field) - getattr(before, field)
                    for field in ("read_bytes", "written_bytes", "pageins")
                }
                require(0 < len(raw) <= 16 << 20, "Invalid Metal record size")
                row["trace_bytes"] = len(raw)
                row["ranges"] = base64.b64encode(zlib.compress(raw)).decode(
                    "ascii"
                )

        with (
            patch.dict(os.environ, EVON_GRAPH_TRACE=str(trace)),
            patch.object(guarded, "__file__", __file__),
            patch.object(study, "ask", measured),
        ):
            guarded.run(output)


if __name__ == "__main__":
    with patch.object(guarded, "FOLDER", FOLDER):
        if sys.argv[1] == "--worker":
            raise SystemExit(guarded.worker())
        run(Path(sys.argv[1]))
