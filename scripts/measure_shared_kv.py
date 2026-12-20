"""AX-03. Compare sparse Metal head groups with the pinned F16 reference."""

import json
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import hardware, memory

ORDER = (1, 2, 4) + (1, 2, 4, 4, 2, 1) * 3
SIZES = (2048, 1024)


def render(folder, paired):
    """Inline only the required F16 variants of the locked embedded shader."""
    kernels = folder / "ggml-metal/kernels"
    spec = (kernels / "fa_vec_f16.metal").read_text()
    prefix = "kernel_flash_attn_ext_vec_f16_dk256_dv256"
    names = [prefix + s for s in (("_q2_ne1", "_q4_ne1") if paired else ("",))]
    instances = [
        line
        for line in spec.splitlines()
        if any(f'"{n}"' in line for n in names)
    ]
    require(len(instances) == len(names), "Unknown F16 kernel")
    return (
        (spec.split("template [[host_name")[0] + "\n".join(instances))
        .replace('#include "common.h"', "")
        .replace(
            '#include "dequantize.h"', (kernels / "dequantize.h").read_text()
        )
        .replace('#include "common.h"', (kernels / "common.h").read_text())
        .replace(
            '#include "ggml-common.h"', (folder / "ggml-common.h").read_text()
        )
        .replace(
            '#include "ggml-metal-impl.h"',
            (folder / "ggml-metal/ggml-metal-impl.h").read_text(),
        )
        .replace(
            '#include "fa_vec_common.metal"',
            (kernels / "fa_vec_common.metal").read_text(),
        )
    )


def grade(lines, *, registers=False):
    """Check every lane comparison and apply the paired rule to each size."""
    rows = iter(lines)
    eligible = {2, 4}
    summary = {}
    for size in SIZES:
        times = {1: [], 2: [], 4: []}
        for index, group in enumerate(ORDER):
            row = next(rows, "").split()
            require(
                len(row) == 8
                and row[:3] == list(map(str, (size, index, group)))
                and 0 < float(row[3]) < 10000
                and row[4:7] == ["true"] * 3
                and int(row[7])
                == (4128 if registers and group > 1 else 7168 * group + 512),
                "Invalid timing, scratch, parity, tail or guard",
            )
            if index >= 3:
                times[group].append(float(row[3]))
        reference = statistics.median(times[1])
        summary[str(size)] = {}
        for group, values in times.items():
            median = statistics.median(values)
            wins = sum(a < b for a, b in zip(values, times[1], strict=True))
            summary[str(size)][str(group)] = dict(
                ms=median, wins=wins, ratio=median / reference
            )
            if wins < 5 or median > 0.9 * reference:
                eligible.discard(group)
    require(next(rows, None) is None, "Trailing intervals")
    return dict(shapes=summary, eligible=sorted(eligible))


def run(path, *, registers=False):
    """Keep both rendered source digests, compiler failures and partial runs."""
    host = hardware.identity()
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and memory.pressure() == 1
        and sha(archive) == SOURCE_SHA256,
        "Invalid probe host or source",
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
        src = base / f"llama.cpp-{UPSTREAM}"
        before, after = base / "stock.metal", base / "paired.metal"
        before.write_text(render(src / "ggml/src", False))
        if registers:
            after.write_text(
                before.read_text()
                + "\n"
                + (OVERLAY / "sparse_registers.metal").read_text()
            )
        else:
            subprocess.run(
                [
                    "/usr/bin/patch",
                    "-p1",
                    "-f",
                    "-i",
                    OVERLAY / "share-kv.patch",
                ],
                cwd=src,
                check=True,
            )
            after.write_text(render(src / "ggml/src", True))
        data.update(reference=sha(before), candidate=sha(after))
        save(path, data)
        exe = base / "gpu"
        for args in (
            ["xcrun", "swiftc", "-O", "tests/metal/share_kv.swift", "-o", exe],
            [exe, before, after] + (["--registers"] if registers else []),
        ):
            p = subprocess.run(args, text=True, capture_output=True)
            data.update(lines=p.stdout.splitlines(), returncode=p.returncode)
            if p.returncode:
                data["error"] = (
                    p.stderr[:1600]
                    .replace(str(base), "<tmp>")
                    .replace(str(ROOT), "<root>")
                )
                print(data["error"])
            save(path, data)
            p.check_returncode()
        require(memory.pressure() == 1, "Memory pressure")
        data["report"] = grade(data["lines"], registers=registers)
        save(path, data)
        print(json.dumps(data["report"], indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), registers=sys.argv[2:] == ["--registers"])
