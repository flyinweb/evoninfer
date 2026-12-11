"""Measure other processes' CPU use during a local Mac benchmark."""

import os
import subprocess
import threading
import time
from contextlib import contextmanager
from itertools import pairwise

INTERVAL = 3


class CpuContention(RuntimeError):
    """Sustained outside CPU work invalidated the timing window."""


def wait_idle():
    """Require three low-load samples before starting a new pair of workers."""
    quiet = 0
    limit = 12.5 * (os.cpu_count() or 1)
    while quiet < 3:
        quiet = quiet + 1 if sample()["total_cpu_pct"] < limit else 0
        if quiet < 3:
            time.sleep(INTERVAL)


def outside_cpu(rows, owner):
    """Exclude the driver, its serving processes and its supervising ancestors."""
    processes = {p: (parent, cpu) for p, parent, cpu in rows}
    ancestors = set()
    current = owner
    while current in processes and current not in ancestors:
        ancestors.add(current)
        current = processes[current][0]
    children = {}
    for pid, (parent, _) in processes.items():
        children.setdefault(parent, []).append(pid)
    ours = set()
    stack = [owner]
    while stack:
        pid = stack.pop()
        if pid not in ours:
            ours.add(pid)
            stack.extend(children.get(pid, ()))
    ignored = ours | ancestors
    usage = [cpu for p, (_, cpu) in processes.items() if p not in ignored]
    return {
        "total_cpu_pct": round(sum(usage), 1),
        "max_cpu_pct": max(usage, default=0),
    }


def sample():
    """Read aggregate CPU only. Do not capture process names or command lines."""
    output = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,pcpu="],
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    rows = [
        (int(p), int(parent), float(cpu))
        for p, parent, cpu in (
            line.split() for line in output.splitlines() if line.strip()
        )
    ]
    return outside_cpu(rows, os.getpid())


def contention(samples, limit):
    """Two successive samples above the limit flag sustained outside work."""
    return any(
        a["total_cpu_pct"] >= limit and b["total_cpu_pct"] >= limit
        for a, b in pairwise(samples)
    )


@contextmanager
def monitor(record, *, enforce=True):
    """Record outside CPU during an arm and optionally reject contended timing."""
    started = time.monotonic()
    limit = 25 * (os.cpu_count() or 1)
    samples = []
    record.update(interval_s=INTERVAL, limit_cpu_pct=limit, samples=samples)
    stop = threading.Event()
    errors = []

    def capture():
        samples.append(
            dict(elapsed_s=round(time.monotonic() - started, 2), **sample())
        )

    def watch():
        try:
            while not stop.wait(INTERVAL):
                capture()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            errors.append(type(error).__name__)

    capture()
    if enforce and samples[0]["total_cpu_pct"] >= limit:
        time.sleep(INTERVAL)
        capture()
        if contention(samples, limit):
            record["contended"] = True
            raise CpuContention(
                "Sustained external CPU load before the timed arm"
            )
    worker = threading.Thread(target=watch, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        capture()
        record["contended"] = contention(samples, limit)
        if errors:
            record["sampling_error"] = errors[0]
    if errors:
        raise RuntimeError("Host CPU sampling failed during the arm")
    if enforce and record["contended"]:
        raise CpuContention("Sustained external CPU load during the arm")
