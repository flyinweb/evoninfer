"""AX-03. Screen sparse SIMD matrix attention against the frozen vector kernel."""

import json
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from measure_shared_kv import render
from perf_journal import save, sha

from evoninfer import hardware, memory


def grade(lines):
    """Keep all timed and untimed numerical checks, including singleton tails."""
    rows = iter(lines)
    report = {}
    for size in (2048, 1024):
        times = {1: [], 8: []}
        absolute = relative = 0
        for i, group in enumerate([1, 8] + [1, 8, 8, 1] * 3):
            row = next(rows, "").split()
            require(
                len(row) == 9
                and row[:3] == list(map(str, (size, i, group)))
                and row[7:] == ["true", "true"],
                "Shape or guard",
            )
            ms, err, l2 = map(float, row[3:6])
            require(
                0 < ms < 10000
                and 0 <= err <= 2e-5
                and 0 <= l2 <= 5e-5
                and 0 <= int(row[6]) <= size * 4096
                and (group == 8 or err == l2 == int(row[6]) == 0),
                "Numerical mismatch",
            )
            absolute = max(absolute, err)
            relative = max(relative, l2)
            if i >= 2:
                times[group].append(ms)
        a, b = times.values()
        ratio = statistics.median(b) / statistics.median(a)
        wins = sum(x > y for x, y in zip(a, b, strict=True))
        spread = max(a) / min(a)
        report[str(size)] = dict(
            stock_ms=statistics.median(a),
            matrix_ms=statistics.median(b),
            ratio=ratio,
            wins=wins,
            spread=spread,
            max_error=absolute,
            relative_l2=relative,
            shape_pass=ratio <= 0.7 and wins >= 5 and spread <= 1.2,
        )
    require(next(rows, None) is None, "Unexpected interval")
    return report


def run(path):
    """Record source identity and any failed compiler or numerical check."""
    host = hardware.identity()
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and memory.pressure() == 1
        and sha(archive) == SOURCE_SHA256,
        "Host or archive",
    )
    data = dict(host=host, lines=[])
    save(path, data)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        with tarfile.open(archive) as bundle:
            prefix = f"llama.cpp-{UPSTREAM}/ggml/src/ggml-"
            for member in bundle:
                if member.name.startswith(
                    (prefix + "metal/", prefix + "common.h")
                ):
                    bundle.extract(member, base, filter="data")
        before, after = base / "ref.metal", base / "mma.metal"
        before.write_text(
            render(base / f"llama.cpp-{UPSTREAM}/ggml/src", False)
        )
        after.write_text(
            before.read_text()
            + "\n"
            + (OVERLAY / "sparse_mma.metal").read_text()
        )
        data.update(reference=sha(before), candidate=sha(after))
        exe = base / "probe"
        for args in (
            ["xcrun", "swiftc", "-O", "tests/metal/mma_kv.swift", "-o", exe],
            [exe, before, after],
        ):
            p = subprocess.run(args, text=True, capture_output=True)
            data.update(lines=p.stdout.splitlines(), returncode=p.returncode)
            if p.returncode:
                data["error"] = (
                    p.stderr[:1200]
                    .replace(tmp, "<tmp>")
                    .replace(str(ROOT), "<root>")
                )
                print(data["error"])
            save(path, data)
            p.check_returncode()
        require(memory.pressure() == 1, "Memory pressure")
        data["report"] = grade(data["lines"])
        save(path, data)
        print(json.dumps(data["report"], indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
