"""Build the guarded 42.34 s candidate without touching installed readers."""

import difflib
import shutil
import tempfile
from pathlib import Path

from build_mma_metal import OVERLAY, ROOT, UPSTREAM, build_reader, overlay, sha

SHADER = "23ef0cc23d95b1a15f03da95bf4af248497cbcd0054cb9856fd68dd8174c5a9e"
RESEARCH = "be78583e3443ee7364aee14af0c93e2e34db9a08b7fd262ec29642010f189839"


def guarded_overlay(archive):
    """Preserve the frozen shader bytes. Exclude the study's file I/O and assertion."""
    original = OVERLAY / "thin-mma.patch"
    if sha(OVERLAY / "sparse_mma.metal") != SHADER or sha(original) != RESEARCH:
        raise ValueError(
            "Frozen Metal source changed. Requalify the new candidate."
        )
    shader = overlay(archive)
    if not shader.startswith(original.read_text()):
        raise ValueError("Unrecognized research dispatch overlay")
    path = "ggml/src/ggml-metal/frozen_mma.h"
    header = difflib.unified_diff(
        [],
        (OVERLAY / "frozen_mma.h").read_text().splitlines(True),
        "/dev/null",
        "b/" + path,
    )
    return (
        "".join(header)
        + (OVERLAY / "frozen-mma.patch").read_text()
        + shader[len(original.read_text()) :]
    )


def stage_reader(work, source, destination):
    """Install a complete private reader atomically, preserving the stock backend."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        temp = Path(folder)
        patch = temp / "guarded.patch"
        patch.write_text(guarded_overlay(work / f"llama-{UPSTREAM}.tar.gz"))
        module = build_reader(work, temp, metal_patch=patch)
        stage = temp / "stage"
        shutil.copytree(source, stage, symlinks=True)
        target = stage / "libggml-metal.so"
        if (
            module.name != target.name
            or target.is_symlink()
            or not target.is_file()
        ):
            raise ValueError("Unexpected Metal backend layout")
        shutil.copy2(module, target)
        (stage / "evon-frozen-mma-v1").write_text(SHADER + "\n")
        stage.rename(destination)


if __name__ == "__main__":
    work = ROOT / ".build/reader"
    stage_reader(
        work, work / "libexec/llama", ROOT / ".build/release08/guarded/llama"
    )
