"""Shared resource limits and shard inventory for the disk-backed Qwen model."""

from pathlib import Path

VARIANT = "GGUF UD-IQ1_S"
MIN_BUDGET = 12 << 30
MAX_CONTEXT = 16384
KERNEL = "llama.cpp b13104 · disk-mapped IQ1_S"


def files(directory):
    """Use the exact two shards reviewed by the setup wizard."""
    from evoninfer.model_files import catalog

    paths = []
    for item in catalog()[VARIANT]["files"]:
        path = Path(directory) / item["path"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(
                f"Prepare both {VARIANT} files in Model setup. Missing or incomplete: {path.name}"
            )
        paths.append(path)
    return sorted(paths)
