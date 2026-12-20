"""Measure sequential GDN loop expansion with output and carry-state equality."""

import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import hardware, memory


def source():
    """Resolve only the pinned recurrent shader and its two local headers."""
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    require(sha(archive) == SOURCE_SHA256, "Unknown source")
    with tarfile.open(archive) as bundle:

        def read(name):
            path = f"llama.cpp-{UPSTREAM}/ggml/src/ggml-metal/{name}"
            return bundle.extractfile(path).read().decode()

        return (
            read("kernels/gated_delta_net.metal")
            .replace('#include "common.h"', read("kernels/common.h"))
            .replace('#include "ggml-metal-impl.h"', read("ggml-metal-impl.h"))
        )


def run(output):
    """Keep all GPU intervals, including compilation warmups and failed checks."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1,
        "Wrong host or pressure",
    )
    raw = source()
    marker = "    for (short t = 0; t < args.ne22; t++) {"
    require(raw.count(marker) == 2, "Missing token loop")
    data = dict(host=host, runs=[], medians={})
    save(output, data)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        paths = []
        for unroll in (1, 2, 4):
            shader = tmp / f"gdn-{unroll}.metal"
            shader.write_text(
                raw
                if unroll == 1
                else raw.replace(
                    marker,
                    f"#pragma clang loop unroll_count({unroll})\n" + marker,
                    1,
                )
            )
            paths.append(shader)
        exe = tmp / "probe"
        subprocess.run(
            ["xcrun", "swiftc", "-O", "tests/metal/gdn_probe.swift", "-o", exe],
            check=True,
        )
        proc = subprocess.run([exe, *paths], capture_output=True, text=True)
        data["returncode"] = proc.returncode
        data["log"] = proc.stdout.splitlines()
        save(output, data)
        if proc.returncode:
            print(proc.stderr[:1400])
            proc.check_returncode()
        for line in data.pop("log"):
            n, index, arm, ms, equal, guard = line.split()
            data["runs"].append(
                dict(
                    tokens=int(n),
                    index=int(index),
                    unroll=1 << int(arm),
                    ms=float(ms),
                    equal=equal == "true",
                    guard=guard == "true",
                )
            )
        save(output, data)
        require(
            len(data["runs"]) == 75 and memory.pressure() == 1,
            "Missing rows or pressure",
        )
        for n in (1, 127, 1024, 2048, 4096):
            rows = [r for r in data["runs"] if r["tokens"] == n]
            require(
                [r["unroll"] for r in rows]
                == [1, 2, 4] + [1, 2, 4, 4, 2, 1] * 2
                and all(
                    r["index"] == i
                    and r["equal"]
                    and r["guard"]
                    and r["ms"] > 0
                    for i, r in enumerate(rows)
                ),
                "Missing equality or order",
            )
            data["medians"][n] = [
                statistics.median(r["ms"] for r in rows[3:] if r["unroll"] == u)
                for u in (1, 2, 4)
            ]
            print(n, data["medians"][n])
        save(output, data)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
