"""Create a private AX-02 reader with the same trace and a new checkpoint policy."""

import tempfile
from pathlib import Path

from build_line_reader import build_private
from build_paged_reader import OVERLAY, ROOT

DEST = ROOT / ".build/interior-checkpoint/llama"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        patch = Path(tmp) / "interior.patch"
        patch.write_bytes(
            (OVERLAY / "checkpoint-trace.patch").read_bytes()
            + (OVERLAY / "interior-checkpoint.patch").read_bytes()
        )
        build_private(DEST, server_patch=patch)
