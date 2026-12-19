"""Build the AX-05 grammar probe outside the default reader directory."""

import shutil
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, build_reader

DEST = ROOT / ".build/line-contract/llama"


def build_private(destination, **overlays):
    """Publish one private copy only after compiling the grammar library."""
    source = ROOT / ".build/reader"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp)
        lib = build_reader(source, root, **overlays)
        new = root / "llama"
        shutil.copytree(source / "libexec/llama", new, symlinks=True)
        target = new / lib.name
        if not target.is_file() or target.is_symlink():
            raise ValueError("Unexpected private library layout")
        target.unlink()
        shutil.copy2(lib, target)
        previous = root / "previous"
        if destination.exists():
            destination.rename(previous)
        try:
            new.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise


if __name__ == "__main__":
    build_private(DEST, common_patch=OVERLAY / "line-contract.patch")
