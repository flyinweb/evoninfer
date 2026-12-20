"""Stage the frozen Metal implementation on a clean portable reader build."""

import json
import shutil
import tempfile
from pathlib import Path

import build_paged_reader
from desktop_download import digest


def install_gguf(stage, work, temp):
    """Build both paths from one verified archive without reusing study binaries."""
    import build_adaptive_mma as adaptive

    with tempfile.TemporaryDirectory(dir=temp) as folder:
        base = Path(folder)
        build_paged_reader.install_gguf(base, work, temp)
        archive = base / f"llama-{build_paged_reader.UPSTREAM}.tar.gz"
        shutil.copyfile(work / archive.name, archive)
        if digest(archive) != build_paged_reader.SOURCE_SHA256:
            raise ValueError("The portable reader archive changed")
        # The frozen builder resolves its sibling libexec tree from the archive.
        previous = adaptive.oracle.ARCHIVE
        try:
            adaptive.oracle.ARCHIVE = archive
            adaptive.build(stage / "libexec/llama")
        finally:
            adaptive.oracle.ARCHIVE = previous


def seal_reader(folder):
    """Rebind signed Mach-O hashes before sealing the outer bundle."""
    from evoninfer.engine import metal_route

    marker = folder / metal_route.MARKER
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("Missing adaptive Metal manifest")
    manifest = json.loads(marker.read_bytes())
    if manifest["shader"] != metal_route.SHADER or set(
        manifest["assets"]
    ) != set(metal_route.ASSETS):
        raise ValueError("Unexpected adaptive Metal assets")
    for name, previous in manifest["assets"].items():
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid Metal asset")
        current = digest(path)
        if name.endswith(".metal") and current != previous:
            raise ValueError("Unsigned Metal source changed")
        manifest["assets"][name] = current
    marker.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    metal_route._verify(folder)
