"""AX-03. Verify frozen sparse attention against a scalar CPU oracle."""

import json
import math
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from build_frozen_mma import SHADER
from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from measure_shared_kv import render
from perf_journal import load, read_plan, read_receipt, save, sha

from evoninfer import hardware, memory

SOURCE = OVERLAY / "sparse_mma.metal"
ABI = ROOT / "tests/metal/mma_kv.swift"
PROBE = ROOT / "tests/metal/mma_oracle.swift"
ARCHIVE = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
SHAPES = [
    (n, width, rows)
    for n in (1024, 2048)
    for width, rows in ((32, 9), (64, 12), (2080, 18))
]


def grade(lines):
    """No averaging across widths or partial credit for a failed boundary."""
    result = []
    for line, (n, width, samples) in zip(lines, SHAPES, strict=True):
        fields = line.split()
        require(
            len(fields) == 9
            and list(map(int, fields[:4])) == [n, width, samples, n * 4096]
            and fields[6:] == ["true"] * 3,
            "Incomplete or unsafe output",
        )
        peak, relative = map(float, fields[4:6])
        require(
            math.isfinite(peak)
            and math.isfinite(relative)
            and 0 <= peak <= 2e-5
            and 0 <= relative <= 5e-5,
            "Scalar oracle mismatch",
        )
        result.append(
            dict(
                queries=n,
                padded=width,
                finite_values=n * 4096,
                checked_values=samples * 4096,
                max_error=peak,
                relative_l2=relative,
            )
        )
    return result


def swift():
    """Share the original constant-buffer ABI. Do not run the old timing probe."""
    source = ABI.read_text()
    marker = "func probe(_ n: Int)"
    require(source.count(marker) == 1, "Unexpected Metal probe layout")
    return source.partition(marker)[0] + PROBE.read_text()


def run(path):
    """Keep failures and compiler diagnostics. No inference service is started."""
    host = hardware.identity()
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and memory.pressure() == 1
        and sha(ARCHIVE) == SOURCE_SHA256
        and sha(SOURCE) == SHADER,
        "Unexpected target, shader, archive or memory pressure",
    )
    data = dict(host=host, lines=[])
    save(path, data)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        with tarfile.open(ARCHIVE) as bundle:
            prefix = f"llama.cpp-{UPSTREAM}/ggml/src/ggml-"
            for member in bundle:
                if member.name.startswith(
                    (prefix + "metal/", prefix + "common.h")
                ):
                    bundle.extract(member, folder, filter="data")
        lib = folder / "library.metal"
        mma = folder / "mma.metal"
        lib.write_text(render(folder / f"llama.cpp-{UPSTREAM}/ggml/src", False))
        mma.write_text(lib.read_text() + "\n" + SOURCE.read_text())
        program = folder / "main.swift"
        program.write_text(swift())
        data.update(program=sha(program), candidate=sha(mma))
        exe = folder / "oracle"
        for phase, args in [
            ("compile", ["xcrun", "swiftc", "-O", program, "-o", exe]),
            ("probe", [exe, lib, mma]),
        ]:
            require(memory.pressure() == 1, "Pressure before probe")
            data["phase"] = phase
            save(path, data)
            try:
                p = subprocess.run(
                    args, text=True, capture_output=True, timeout=180
                )
            except subprocess.TimeoutExpired as exc:
                data.update(
                    error="Timeout",
                    lines=(exc.stdout or b"")
                    .decode("utf-8", "replace")
                    .splitlines(),
                )
                save(path, data)
                raise
            data.update(
                phase=phase,
                lines=p.stdout.splitlines(),
                returncode=p.returncode,
            )
            if p.returncode:
                data["error"] = (
                    p.stderr[:1200]
                    .replace(name, "<tmp>")
                    .replace(str(ROOT), "<root>")
                )
            save(path, data)
            p.check_returncode()
        data["pressure"] = memory.pressure()
        save(path, data)
        require(data["pressure"] == 1, "Pressure during probe")
        data["report"] = grade(data["lines"])
        save(path, data)


def audit(path):
    """Recheck the shader identity and every independently graded shape."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-mma-oracle-v1"
        and plan["command"]
        == [".venv/bin/python", "-u", "scripts/check_mma_oracle.py", "{output}"]
        and data["phase"] == "probe"
        and data["returncode"] == 0
        and data["pressure"] == 1
        and data["host"] == receipt["hardware"]
        and receipt["inputs_sha256"]["source"] == SHADER
        and receipt["inputs_sha256"]["archive"] == SOURCE_SHA256
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in receipt["inputs_sha256"].items()
            if k != "archive"
        ),
        "Unbound oracle result",
    )
    report = grade(data["lines"])
    require(report == data["report"], "Changed oracle verdict")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2, allow_nan=False))
    else:
        run(Path(sys.argv[1]))
