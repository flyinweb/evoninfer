"""Build the AX-03 register study without installing it into any service."""

import difflib
import shutil
import tarfile
import tempfile
from pathlib import Path

from build_paged_reader import (
    OVERLAY,
    ROOT,
    SOURCE_SHA256,
    UPSTREAM,
    build_reader,
)
from perf_journal import sha


def overlay(archive):
    """Append the exact measured shader to the embedded FP16 library."""
    if sha(archive) != SOURCE_SHA256:
        raise ValueError("Unexpected reader source")
    name = "ggml/src/ggml-metal/kernels/fa_vec_f16.metal"
    with tarfile.open(archive) as bundle:
        source = (
            bundle.extractfile(f"llama.cpp-{UPSTREAM}/{name}").read().decode()
        )
    kernel = (OVERLAY / "sparse_registers.metal").read_text()
    patch = difflib.unified_diff(
        source.splitlines(True),
        (source + "\n" + kernel).splitlines(True),
        "a/" + name,
        "b/" + name,
    )
    return (OVERLAY / "thin-stripe4.patch").read_text() + "".join(patch)


def main():
    """Copy all other libraries intact and refuse to overwrite a trial."""
    work = ROOT / ".build/reader"
    out = ROOT / ".build/thin/stripe4"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        patch = tmp / "stripe.patch"
        patch.write_text(overlay(work / f"llama-{UPSTREAM}.tar.gz"))
        module = build_reader(work, tmp, metal_patch=patch)
        stage = tmp / "stage"
        shutil.copytree(work / "libexec/llama", stage, symlinks=True)
        shutil.copy2(module, stage / module.name)
        stage.rename(out / "llama")


if __name__ == "__main__":
    main()
