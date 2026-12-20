"""Build a separate device-calibrated reader without changing the frozen archive."""

import difflib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import build_frozen_mma as frozen
import check_mma_oracle as oracle
from build_paged_reader import OVERLAY, ROOT, UPSTREAM, build_reader
from measure_shared_kv import render
from perf_journal import sha

DESTINATION = ROOT / ".build/release08/adaptive/llama"
HEADER = OVERLAY / "adaptive_mma.h"


def replace(text, before, after):
    """Fail on any upstream drift rather than patch an ambiguous location."""
    if text.count(before) != 1:
        raise ValueError("Unexpected Metal source layout: " + before[:56])
    return text.replace(before, after)


def overlay(archive):
    """Keep every frozen type, shape and fallback guard and verify the live SIMD width."""
    diff = frozen.guarded_overlay(archive)
    path = "ggml/src/ggml-metal/"
    diff = replace(
        diff,
        '+#include "frozen_mma.h"',
        '+#include "frozen_mma.h"\n+#include "adaptive_mma.h"',
    )
    diff = replace(diff, "@@ -10,6 +10,9 @@", "@@ -10,6 +10,10 @@")
    diff = replace(
        diff,
        'evon::allows_matrix(std::getenv("EVON_FROZEN_MMA"), props_dev->desc,',
        'evon::calibrated_matrix(std::getenv("EVON_MMA_ROWS"), std::getenv("EVON_MMA_GPU"),',
    )
    diff = replace(
        diff,
        "props_dev->has_simdgroup_mm, ne01,",
        "props_dev->desc, props_dev->has_unified_memory, props_dev->has_simdgroup_reduction, props_dev->has_simdgroup_mm, ne01,",
    )
    diff = replace(
        diff,
        "return nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(candidate);",
        "return evon_metal_simd_width(candidate) == 32 && nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(candidate);",
    )
    diff += "".join(
        difflib.unified_diff(
            [],
            HEADER.read_text().splitlines(True),
            "/dev/null",
            "b/" + path + HEADER.name,
        )
    )
    with tarfile.open(archive) as bundle:
        for suffix, body in (
            ("h", ";"),
            (
                "m",
                " {\n    return pipeline.pipeline->obj.threadExecutionWidth;\n}",
            ),
        ):
            name = path + "ggml-metal-device." + suffix
            original = (
                bundle.extractfile(f"llama.cpp-{UPSTREAM}/" + name)
                .read()
                .decode()
            )
            anchor = "int ggml_metal_pipeline_max_theads_per_threadgroup("
            patched = replace(
                original,
                anchor,
                "int evon_metal_simd_width(struct ggml_metal_pipeline_with_params pipeline)"
                + body
                + "\n\n"
                + anchor,
            )
            diff += "".join(
                difflib.unified_diff(
                    original.splitlines(True),
                    patched.splitlines(True),
                    "a/" + name,
                    "b/" + name,
                )
            )
    return diff


def program():
    """Compile ABI, scalar checks and paired timings into a local offline helper."""
    code = oracle.ABI.read_text()
    check = oracle.PROBE.read_text()
    caps = r"""
let vector = try pipeline(1)
let supported = device.supportsFamily(.apple7) && device.hasUnifiedMemory &&
    matrix.threadExecutionWidth == 32 && vector.threadExecutionWidth == 32 &&
    matrix.maxTotalThreadsPerThreadgroup >= 128 && vector.maxTotalThreadsPerThreadgroup >= 128
guard supported else { exit(2) }
let caps: [String: Any] = ["gpu": device.name, "unified": device.hasUnifiedMemory,
    "apple7": device.supportsFamily(.apple7), "simd": matrix.threadExecutionWidth,
    "threads": matrix.maxTotalThreadsPerThreadgroup,
    "working_set": device.recommendedMaxWorkingSetSize, "ram": ProcessInfo.processInfo.physicalMemory]
print(String(decoding: try JSONSerialization.data(withJSONObject: caps), as: UTF8.self))
fflush(stdout)
"""
    check = replace(
        check,
        "let matrix = try pipeline(8)",
        "let matrix = try pipeline(8)\n" + caps,
    )
    return replace(
        code, "func probe(_ n: Int)", check + "\nfunc probe(_ n: Int)"
    )


def build(destination=DESTINATION):
    """Publish the plugin and self-test together in a private build directory."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder)
        patch = temp / "adaptive.patch"
        patch.write_text(overlay(oracle.ARCHIVE))
        module = build_reader(oracle.ARCHIVE.parent, temp, metal_patch=patch)
        stage = temp / "stage"
        shutil.copytree(
            oracle.ARCHIVE.parent / "libexec/llama", stage, symlinks=True
        )
        target = stage / "libggml-metal.so"
        if (
            target.is_symlink()
            or not target.is_file()
            or module.name != target.name
        ):
            raise ValueError("Unexpected reader layout")
        shutil.copy2(module, target)
        probe = temp / "main.swift"
        probe.write_text(program())
        helper = stage / "evon-metal-check"
        subprocess.run(
            [
                "xcrun",
                "swiftc",
                "-O",
                "-target",
                "arm64-apple-macos13.3",
                probe,
                "-o",
                helper,
            ],
            check=True,
        )
        # Use the same original vector library as the controlled scalar study.
        with tarfile.open(oracle.ARCHIVE) as bundle:
            base = temp / "oracle"
            for member in bundle:
                if member.name.startswith(
                    f"llama.cpp-{UPSTREAM}/ggml/src/ggml-"
                ) and (
                    "/ggml-metal/" in member.name
                    or member.name.endswith("/ggml-common.h")
                ):
                    bundle.extract(member, base, filter="data")
        lib = render(base / f"llama.cpp-{UPSTREAM}/ggml/src", False)
        stock = stage / "evon-vector.metal"
        matrix = stage / "evon-matrix.metal"
        stock.write_text(lib)
        matrix.write_text(lib + "\n" + oracle.SOURCE.read_text())
        assets = {
            p.name: sha(p)
            for p in (helper, stock, matrix, target, stage / "llama-server")
        }
        (stage / "evon-adaptive-mma-v1").write_text(
            json.dumps(
                dict(shader=frozen.SHADER, assets=assets), sort_keys=True
            )
            + "\n"
        )
        stage.rename(destination)


if __name__ == "__main__":
    build()
