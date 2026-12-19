"""Build the AX-05 grammar probe outside the default reader directory."""

import shutil
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, build_reader

DEST = ROOT / ".build/line-contract/llama"


def main():
    """Publish one private copy only after compiling the grammar library."""
    source = ROOT / ".build/reader"
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        root = Path(temp)
        lib = build_reader(
            source, root, common_patch=OVERLAY / "line-contract.patch"
        )
        new = root / "llama"
        shutil.copytree(source / "libexec/llama", new, symlinks=True)
        target = new / lib.name
        if not target.is_file() or target.is_symlink():
            raise ValueError("Unexpected common library layout")
        target.unlink()
        shutil.copy2(lib, target)
        previous = root / "previous"
        if DEST.exists():
            DEST.rename(previous)
        try:
            new.rename(DEST)
        except OSError:
            if previous.exists():
                previous.rename(DEST)
            raise


if __name__ == "__main__":
    main()
