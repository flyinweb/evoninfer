"""Compare dense Q4_K and Q5_K tiles with the pinned, unmodified GPU source."""

import subprocess
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, SOURCE_SHA256, UPSTREAM
from check_agent_32k import require
from check_thin_metal import render
from perf_journal import sha


def main():
    """Compile both shader variants and compare all outputs including guard rows."""
    archive = ROOT / f".build/reader/llama-{UPSTREAM}.tar.gz"
    require(sha(archive) == SOURCE_SHA256, "Unexpected reader archive")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        source = tmp / f"llama.cpp-{UPSTREAM}"
        with tarfile.open(archive) as bundle:
            prefix = f"{source.name}/ggml/src/ggml-"
            for item in bundle:
                if item.name.startswith(
                    (prefix + "metal/", prefix + "common.h")
                ):
                    bundle.extract(item, tmp, filter="data")
        metal = source / "ggml/src"
        base, candidate = tmp / "base.metal", tmp / "candidate.metal"
        base.write_text(render(metal))
        subprocess.run(
            ["/usr/bin/patch", "-p1", "-f", "-i", OVERLAY / "thin-alt.patch"],
            cwd=source,
            check=True,
        )
        candidate.write_text(render(metal))
        subprocess.run(
            [
                "xcrun",
                "swift",
                "tests/metal/alt_projection.swift",
                base,
                candidate,
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
