"""Check explicit adjacent K/V loads against the original SIMD matrix path."""

import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import measure_mma_kv as probe
from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import hardware, memory


def paired(source):
    """The head dimension is 256 and both lane columns form aligned pairs."""
    for name, mat, cast in (("k", "km", ""), ("v", "vm", "float")):
        first = f"{mat}.thread_elements()[0] = {cast}({name}[8*d+c]);"
        second = f"{mat}.thread_elements()[1] = {cast}({name}[8*d+c+1]);"
        if not cast:
            first = first.replace("(k[8*d+c])", "k[8*d+c]")
            second = second.replace("(k[8*d+c+1])", "k[8*d+c+1]")
        require(
            source.count(first) == source.count(second) == 1,
            "Unexpected matrix source",
        )
        fetch = f"const half2 pair_{name} = ((device const half2 *){name})[4*d+c/2];"
        source = source.replace(
            first,
            fetch
            + "\n                "
            + first.replace(f"{name}[8*d+c]", f"pair_{name}.x"),
        )
        source = source.replace(
            second, second.replace(f"{name}[8*d+c+1]", f"pair_{name}.y")
        )
    return source


def harness(text):
    """Keep the data and oracle. Both arms now launch a single group of eight heads."""
    start = text.index("    if group == 8 {")
    end = text.index("\n}", start)
    text = (
        text[:start]
        + """    let fn = libraries[group == 1 ? 0 : 1].makeFunction(name: "evon_sparse_mma")!
    return try device.makeComputePipelineState(function: fn)"""
        + text[end:]
    )
    return (
        text.replace("heads/group", "heads/8")
        .replace("group == 1 ? 4 : 1", "1")
        .replace(
            "if group == 1 { enc.setThreadgroupMemoryLength(7680, index: 0) }",
            "",
        )
    )


def grade(lines):
    """Require bit identity and lower paired medians relative to the matrix reader."""
    report = probe.grade(lines)
    require(all(int(r.split()[6]) == 0 for r in lines), "Matrix result changed")
    for v in report.values():
        v["original_ms"] = v.pop("stock_ms")
        v["paired_ms"] = v.pop("matrix_ms")
        v["shape_pass"] = (
            v["wins"] >= 5 and v["ratio"] <= 0.9 and v["spread"] <= 1.2
        )
    return report


def run(path):
    """Record all command buffers, including warmups and incomplete checks."""
    host = hardware.identity()
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and memory.pressure() == 1
        and sha(archive) == SOURCE_SHA256,
        "Host or source",
    )
    data = dict(host=host, lines=[])
    save(path, data)
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        prefix = f"llama.cpp-{UPSTREAM}/ggml/src/ggml-"
        with tarfile.open(archive) as bundle:
            for member in bundle:
                if member.name.startswith(
                    (prefix + "metal/", prefix + "common.h")
                ):
                    bundle.extract(member, base, filter="data")
        inputs = probe.render(base / f"llama.cpp-{UPSTREAM}/ggml/src", False)
        original = (OVERLAY / "sparse_mma.metal").read_text()
        sources = []
        for name, body in (
            ("original", original),
            ("paired", paired(original)),
        ):
            file = base / (name + ".metal")
            file.write_text(inputs + "\n" + body)
            data[name] = sha(file)
            sources.append(file)
        swift = base / "main.swift"
        swift.write_text(
            harness((ROOT / "tests/metal/mma_kv.swift").read_text())
        )
        data["harness"] = sha(swift)
        exe = base / "probe"
        for command in (
            ["xcrun", "swiftc", "-O", swift, "-o", exe],
            [exe, *sources],
        ):
            p = subprocess.run(command, text=True, capture_output=True)
            data.update(lines=p.stdout.splitlines(), returncode=p.returncode)
            if p.returncode:
                data["error"] = p.stderr[:1000].replace(folder, "<tmp>")
            save(path, data)
            require(
                not p.returncode and memory.pressure() == 1, "Probe or pressure"
            )
        data["report"] = grade(data["lines"])
        save(path, data)
        print(data["report"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
