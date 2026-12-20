"""Build an isolated AX-02 reader with metadata-only checkpoint tracing."""

from build_line_reader import build_private
from build_paged_reader import OVERLAY, ROOT

DEST = ROOT / ".build/checkpoint-trace/llama"

if __name__ == "__main__":
    build_private(DEST, server_patch=OVERLAY / "checkpoint-trace.patch")
