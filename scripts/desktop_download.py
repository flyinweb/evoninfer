"""Verify upstream desktop build inputs before they enter the application."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path


def digest(path):
    """Hash a release input without loading it into memory."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verified_download(work, name, url, checksum):
    """Cache one checksum-pinned upstream runtime input."""
    archive = work / name
    if archive.is_file() and digest(archive) == checksum:
        return archive
    with tempfile.NamedTemporaryFile(dir=work, delete=False) as stream:
        partial = Path(stream.name)
    try:
        with (
            urllib.request.urlopen(url, timeout=120) as source,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(source, out)
        if digest(partial) != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    return archive
