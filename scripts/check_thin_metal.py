"""Compare experimental Metal kernels to pinned GGML without model weights."""

import subprocess
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from perf_journal import sha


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


def main():
    """Check the route permutation and compare every valid projection row."""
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
            ["/usr/bin/patch", "-p1", "-f", "-i", OVERLAY / "thin-tail.patch"],
            cwd=src,
            check=True,
        )
        candidate.write_text(render(metal))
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
