"""Compare experimental Metal kernels to pinned GGML without model weights."""

import argparse
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from perf_journal import save, sha


def render(folder):
    """Inline the headers used by the embedded Metal source."""
    kernels = folder / "ggml-metal/kernels"
    return (
        (kernels / "mul_mm.metal")
        .read_text()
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
    )


def switches(source, mode):
    """Separate static K, lookahead and 8-row skipping for diagnosis."""
    marker = "constant int32_t FC_evon_width"
    replacements = [
        (
            marker,
            "constant bool probe_lead [[function_constant(709)]];\n"
            "constant bool probe_half [[function_constant(710)]];\n" + marker,
            1,
        ),
        ("!FC_evon_width || nr1", "!probe_half || nr1", 1),
        ("if (FC_evon_width)", "if (probe_lead)", 2),
        ("if (FC_evon_width &&", "if (probe_lead &&", 1),
    ]
    for old, new, count in replacements:
        if source.count(old) != count:
            raise ValueError(f"Unexpected Metal template for {old}")
        source = source.replace(old, new)
    if mode in ("stores", "unroll"):
        # Reuse constant 709 for the store bound instead of lookahead.
        if source.count("(second ? 8 : 4)") != 1:
            raise ValueError("Unexpected store loop")
        source = (
            source.replace("bool probe_lead", "bool probe_store")
            .replace("if (probe_lead", "if (false")
            .replace(
                "(second ? 8 : 4)",
                "((!probe_store || nr1 > 8 + (sgitg/2)*NR1H) ? 8 : 4)",
            )
        )
    if mode == "unroll":
        # Hold the writes constant. Only the indexing and loop bounds vary.
        header = "for (short i = 0; i < ((!probe_store || nr1 > 8 + (sgitg/2)*NR1H) ? 8 : 4); i++) {"
        if source.count(header) != 1:
            raise ValueError("Unexpected accumulator writeback")
        start = source.index(header)
        end = source.index("\n        }", start)
        body = source[start + len(header) : end]
        source = (
            source[:start]
            + f"""
        const bool full = nr1 > 8 + (sgitg/2)*NR1H;
        if (probe_store) {{
            for (short i = 0; i < (full ? 8 : 4); i++) {{
                {body}
            }}
        }} else {{
            FOR_UNROLL (short i = 0; i < 8; i++) {{
                if (i < 4 || full) {{
                    {body}
                }}
            }}"""
            + source[end:]
        )
    return source


def probe(output, reference, candidate, mode):
    """Persist completed shapes even if compilation of a later one fails."""
    candidate.write_text(switches(candidate.read_text(), mode))
    data = dict(
        schema=f"evoninfer.thin.{mode}.v1",
        masks=["base", *range(8)],
        shapes=[],
    )
    save(output, data)
    with subprocess.Popen(
        [
            "xcrun",
            "swift",
            "-O",
            "tests/metal/thin_projection.swift",
            reference,
            candidate,
            "--probe",
        ],
        stdout=subprocess.PIPE,
        text=True,
        cwd=ROOT,
    ) as proc:
        for line in proc.stdout:
            shape = json.loads(line)
            data["shapes"].append(shape)
            save(output, data)
            print(shape["type"], shape["k"], flush=True)
        if proc.wait() or len(data["shapes"]) != 12:
            raise ValueError("Incomplete projection probe")


def main():
    """Check the route permutation and compare every valid projection row."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("probe", "stores", "unroll"):
        modes.add_argument("--" + mode, type=Path)
    modes.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    if sha(archive) != SOURCE_SHA256:
        raise ValueError("Expected the pinned reader archive")
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        with tarfile.open(archive) as bundle:
            src = path / f"llama.cpp-{UPSTREAM}"
            prefix = f"{src.name}/ggml/src/ggml-"
            for item in bundle:
                if item.name.startswith(
                    (prefix + "metal/", prefix + "common.h")
                ):
                    bundle.extract(item, path, filter="data")
        metal = src / "ggml/src"
        reference, candidate = path / "base.metal", path / "candidate.metal"
        reference.write_text(render(metal))
        subprocess.run(
            [
                "/usr/bin/patch",
                "-p1",
                "-f",
                "-i",
                OVERLAY
                / ("thin-dense.patch" if args.dense else "thin-tail.patch"),
            ],
            cwd=src,
            check=True,
        )
        candidate.write_text(render(metal))
        if args.dense:
            subprocess.run(
                [
                    "xcrun",
                    "swift",
                    "tests/metal/dense_projection.swift",
                    reference,
                    candidate,
                ],
                cwd=ROOT,
                check=True,
            )
            return
        for mode in ("probe", "stores", "unroll"):
            output = getattr(args, mode)
            if output is not None:
                probe(output, reference, candidate, mode)
                return
        for test, args in (
            ("thin_map", []),
            ("thin_projection", [reference, candidate]),
        ):
            subprocess.run(
                ["xcrun", "swift", f"tests/metal/{test}.swift", *args],
                cwd=ROOT,
                check=True,
            )


if __name__ == "__main__":
    main()
