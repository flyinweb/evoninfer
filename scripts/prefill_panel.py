"""AX-03. Test one temporary tiled expansion per real dense projection."""

import json
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from check_thin_metal import render
from perf_journal import load, save, sha

from evoninfer import hardware, memory

PACK = ROOT / ".build/mixed/expert/evon-00001-of-00002.gguf"
# Exact byte offsets in the locked expert-refit pack. The last field is
# the count across 40 generation layers, excluding the MTP head.
SHAPES = (
    ("q4_K", 2048, 12288, 8160740448, 30),
    ("q4_K", 4096, 2048, 8585413728, 30),
    ("q5_K", 4096, 2048, 8727692384, 10),
    ("q5_K", 2048, 8192, 8733459552, 10),
    ("q4_K", 256, 8192, 8914404448, 80),
    ("q8_0", 2048, 512, 8028161120, 80),
    ("q8_0", 512, 2048, 8027047008, 40),
)
ORDER = [0, 1, 2] + [0, 1, 2, 2, 1, 0] * 3
ROWS = (2048, 1024)


def grade(lines, *, direct=False):
    """Require every dispatch, exact parity, bounds and a per-shape repeat."""
    rows = iter(lines)
    report = {}
    for tokens in ROWS:
        shapes = {}
        for fmt, k, channels, _, count in SHAPES:
            timings = [[], [], []]
            for index, arm in enumerate(ORDER):
                item = next(rows, "").split()
                require(
                    len(item) == 10
                    and item[:6]
                    == list(map(str, (fmt, k, channels, tokens, index, arm)))
                    and 0 < float(item[6]) < 10000
                    and item[7:9] == ["true", "true"]
                    and int(item[9])
                    == (0 if direct else k * (channels + tokens) * 2)
                    <= 56 << 20,
                    "Incomplete, mismatched or invalid GPU dispatch",
                )
                if index >= 3:
                    timings[arm].append(float(item[6]))
            medians = list(map(statistics.median, timings))
            wins = [
                sum(a < b for a, b in zip(t, timings[0], strict=True))
                for t in timings
            ]
            shapes[f"{fmt}/{k}/{channels}"] = dict(
                count=count, ms=medians, wins=wins
            )
        report[str(tokens)] = shapes
    require(next(rows, None) is None, "Trailing rows")
    return report


def run(path, *, direct=False):
    """Preserve raw intervals even if compilation or the first comparison fails."""
    host = hardware.identity()
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    recipe = load(
        ROOT / "docs/performance/experiments/mac16-mixed-expert/recipe.json"
    )
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1
        and sha(archive) == SOURCE_SHA256
        and sha(PACK) == recipe["sha256"],
        "Invalid environment",
    )
    data = dict(host=host, pack=recipe["sha256"], lines=[])
    save(path, data)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        with tarfile.open(archive) as bundle:
            prefix = f"llama.cpp-{UPSTREAM}/ggml/src/ggml-"
            for item in bundle:
                if item.name.startswith(
                    (prefix + "metal/", prefix + "common.h")
                ):
                    bundle.extract(item, tmp, filter="data")
        src = tmp / "panels.metal"
        base = render(tmp / f"llama.cpp-{UPSTREAM}/ggml/src")
        if direct:
            from prefill_direct import variants

            src.write_text(base)
            for suffix, text in zip(
                ("scheduled", "direct"), variants(base), strict=True
            ):
                Path(f"{src}.{suffix}").write_text(text)
        else:
            src.write_text(
                base
                + "\n"
                + (ROOT / "native/evon-ple/prefill_panel.metal").read_text()
            )
        exe = tmp / "probe"
        subprocess.run(
            [
                "xcrun",
                "swiftc",
                "-O",
                "tests/metal/prefill_panel.swift",
                "-o",
                exe,
            ],
            check=True,
        )
        args = [
            f"{fmt},{k},{n},{offset},{r}"
            for r in ROWS
            for fmt, k, n, offset, _ in SHAPES
        ]
        if direct:
            args.insert(0, "--direct")
        proc = subprocess.run(
            [exe, src, PACK, *args], capture_output=True, text=True
        )
        data.update(lines=proc.stdout.splitlines(), returncode=proc.returncode)
        save(path, data)
        if proc.returncode:
            print(proc.stderr[:1600])
            proc.check_returncode()
        require(memory.pressure() == 1, "Pressure during trial")
        data["summary"] = grade(data["lines"], direct=direct)
        save(path, data)
        print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), direct=sys.argv[2:] == ["--direct"])
