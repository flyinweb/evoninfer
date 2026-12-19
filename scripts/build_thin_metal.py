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
        "variant",
        choices=(
            "gqa",
            "trace",
            "scatter",
            "tail",
            "spans",
            "routed",
            "families",
            "dense",
            "wide",
            "alt",
        ),
    )
    variant = parser.parse_args().variant
    build = ROOT / ".build"
    work = build / "reader"
    output = build / "thin" / variant
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        overlay = OVERLAY / f"thin-{variant}.patch"
        if variant in ("routed", "families"):
            # Keep the exact same completion record format as the unsplit study.
            combined = Path(folder) / f"{variant}.patch"
            combined.write_bytes(
                (OVERLAY / "thin-spans.patch").read_bytes()
                + overlay.read_bytes()
            )
            overlay = combined
        module = build_reader(work, Path(folder), metal_patch=overlay)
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
