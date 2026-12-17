"""Reverse the 2048/512 comparison and probe larger Metal batches."""

import sys
from pathlib import Path
from unittest.mock import patch

import measure_32k_cold as cold

ORDER = (2048, 512, 4096, 8192)


def main():
    """Keep the same server, tasks, checkpoint policy and pressure stop."""
    with (
        patch.object(cold, "BATCHES", ORDER),
        patch.object(cold, "__file__", __file__),
    ):
        if sys.argv[1:2] == ["--worker"]:
            return cold.worker()
        return cold.main(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
