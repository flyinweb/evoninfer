"""Stage the pinned, independently launched local engine inside the Mac client."""

import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from package_engine import package

UV_VERSION = "0.11.8"
UV_ARCHIVE_SHA256 = (
    "c729adb365114e844dd7f9316313a7ed6443b89bb5681d409eebac78b0bd06c8"
)
UV_LICENSES = {
    "LICENSE-APACHE": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
    "LICENSE-MIT": "014835144877ea9c926d027ece3e1a26290cf481",
}


def bundle(resources, work):
    """Copy verified native binaries, source, dependency lock and uv notices."""
    archive = work / "setup-engine.tar.gz"
    package(archive)
    cached = work / f"uv-{UV_VERSION}-arm64.tar.gz"
    if (
        not cached.is_file()
        or hashlib.sha256(cached.read_bytes()).hexdigest() != UV_ARCHIVE_SHA256
    ):
        tmp = cached.with_suffix(".partial")
        url = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-aarch64-apple-darwin.tar.gz"
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != UV_ARCHIVE_SHA256:
            raise ValueError("Checksum mismatch for the uv runtime launcher")
        os.replace(tmp, cached)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        with tarfile.open(archive) as pkg:
            pkg.extractall(tmp, filter="data")
        (stage,) = Path(tmp).iterdir()
        launcher = stage / "bin/uv"
        launcher.parent.mkdir()
        with tarfile.open(cached) as pkg, launcher.open("wb") as out:
            shutil.copyfileobj(
                pkg.extractfile("uv-aarch64-apple-darwin/uv"), out
            )
        launcher.chmod(0o755)
        notices = stage / "licenses" / ("uv-" + UV_VERSION)
        notices.mkdir()
        for name, digest in UV_LICENSES.items():
            cache = work / ("uv-" + UV_VERSION + "-" + name)
            if not cache.exists():
                with urllib.request.urlopen(
                    f"https://raw.githubusercontent.com/astral-sh/uv/{UV_VERSION}/{name}",
                    timeout=30,
                ) as source:
                    cache.write_bytes(source.read())
            data = cache.read_bytes()
            if (
                hashlib.sha1(
                    f"blob {len(data)}\0".encode() + data, usedforsecurity=False
                ).hexdigest()
                != digest
            ):
                raise ValueError("Invalid uv license file")
            (notices / name).write_bytes(data)
        destination = resources / "local-engine"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(stage), destination)


if __name__ == "__main__":
    bundle(Path(sys.argv[1]), Path(sys.argv[2]))
