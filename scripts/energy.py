"""Optionally sample Apple CPU and GPU energy during a benchmark interval."""

import contextlib
import json
import math
import select
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_meter():
    """Build the optional macOS IOReport helper outside the serving process."""
    source = ROOT / "scripts/energy_meter.m"
    binary = ROOT / ".build/energy-meter"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(
            [
                "/usr/bin/xcrun",
                "clang",
                "-O2",
                "-fobjc-arc",
                "-framework",
                "Foundation",
                "-lIOReport",
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
    return binary


@contextlib.contextmanager
def sample(binary):
    """Return the available package counters after the timed job completes."""
    result = {}
    if binary is None:
        yield result
        return
    with subprocess.Popen(
        [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:
        try:
            ready, _, _ = select.select([process.stdout], [], [], 5)
            if not ready or process.stdout.readline().strip() != "ready":
                raise RuntimeError(
                    "The required macOS energy channels are unavailable"
                )
            yield result
            output, _ = process.communicate("\n", timeout=8)
            if process.returncode:
                raise RuntimeError("Reading macOS energy counters failed")
            counters = json.loads(output)
            for name in ("cpu_j", "gpu_j"):
                value = counters.get(name)
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("Invalid energy counter " + name)
            result.update(cpu_j=counters["cpu_j"], gpu_j=counters["gpu_j"])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
