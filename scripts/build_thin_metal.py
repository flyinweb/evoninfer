"""Build an isolated Metal study module against the same pinned reader."""

import argparse
import shutil
import tempfile

from build_paged_reader import OVERLAY, ROOT, build_reader


def main():
    """Keep the production and signed reader directories untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("trace", "scatter", "tail"))
    variant = parser.parse_args().variant
    build = ROOT / ".build"
    work = build / "reader"
    output = build / "thin" / variant
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        from pathlib import Path

        module = build_reader(
            work, Path(folder), metal_patch=OVERLAY / f"thin-{variant}.patch"
        )
        base = work / "libexec/llama"
        shutil.copytree(
            base, output / "llama", symlinks=True, dirs_exist_ok=True
        )
        shutil.copy2(module, output / "llama" / module.name)


if __name__ == "__main__":
    main()
