"""Build a private large-batch variant without changing the 2K module."""

import shutil
import tempfile
from pathlib import Path

from build_mma_metal import ROOT, UPSTREAM, build_reader, overlay


def long_patch(archive):
    """Keep the existing kernel but leave small updates on stock Metal."""
    patch = overlay(archive)
    for original, replacement in (
        ("(ne01 == 2048 || ne01 == 1024)", "(ne01 >= 2048 && ne01 <= 4096)"),
        ("if (matrix && ne01 == 2048)", "if (matrix && ne01 == 4096)"),
    ):
        if patch.count(original) != 1:
            raise ValueError("Unexpected dispatch guard")
        patch = patch.replace(original, replacement)
    return patch


def main():
    """Stage a new reader directory with only its Metal image replaced."""
    work = ROOT / ".build/reader"
    out = ROOT / ".build/thin/long-mma"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        patch = tmp / "long.patch"
        patch.write_text(long_patch(work / f"llama-{UPSTREAM}.tar.gz"))
        module = build_reader(work, tmp, metal_patch=patch)
        stage = tmp / "stage"
        shutil.copytree(work / "libexec/llama", stage, symlinks=True)
        shutil.copy2(module, stage / module.name)
        stage.rename(out / "llama")


if __name__ == "__main__":
    main()
