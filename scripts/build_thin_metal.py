"""Build an isolated Metal study module against the same pinned reader."""

import argparse
import shutil
import tempfile
from pathlib import Path

from build_paged_reader import OVERLAY, ROOT, build_reader


def main():
    """Keep the production and signed reader directories untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant", choices=("trace", "scatter", "tail", "spans")
    )
    variant = parser.parse_args().variant
    build = ROOT / ".build"
    work = build / "reader"
    output = build / "thin" / variant
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        module = build_reader(
            work, Path(folder), metal_patch=OVERLAY / f"thin-{variant}.patch"
        )
        base = work / "libexec/llama"
        new = Path(folder) / "new"
        shutil.copytree(base, new, symlinks=True)
        shutil.copy2(module, new / module.name)
        target = output / "llama"
        backup = Path(folder) / "old"
        if target.exists():
            target.rename(backup)
        try:
            new.rename(target)
        except OSError:
            if backup.exists():
                backup.rename(target)
            raise


if __name__ == "__main__":
    main()
