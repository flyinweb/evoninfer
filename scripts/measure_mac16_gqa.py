"""AX-03. Change only the sparse prefill grid in an isolated reader."""

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_mac16_delta as study
from check_agent_32k import require
from measure_thin_metal import MODULE, verify
from perf_journal import ROOT, sha

from evoninfer import config

FOLDER = ROOT / ".build/thin/gqa/llama"
SERVER = study.screen_mac16.server


@contextmanager
def verified(driver, tier, target_only, data, **kwargs):
    """Check the linked image after requests, outside every measured interval."""
    with tempfile.TemporaryDirectory() as tmp:
        marker = Path(tmp) / "eligible"
        with (
            patch.dict(os.environ, AX03_SHAPE=str(marker)),
            SERVER(driver, tier, target_only, data, **kwargs) as client,
        ):
            yield client
            data["metal_sha256"] = verify(FOLDER, 2048)
            require(data["metal_sha256"] == sha(FOLDER / MODULE), "Wrong image")
            require(marker.is_file(), "No eligible sparse dispatch")
            data["sparse_dispatch"] = list(map(int, marker.read_text().split()))
            rows, selected, groups = data["sparse_dispatch"]
            require(
                rows == 2048 and 0 < selected <= 4096 and groups == 4,
                "Unexpected sparse geometry",
            )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        with (
            patch.object(config, "paged_dir", lambda build: FOLDER),
            patch.dict(study.pm.LONG_BATCHES, {study.pm.COLD_MODE: 2048}),
        ):
            raise SystemExit(study.serial.worker())
    with (
        patch.object(study, "__file__", __file__),
        patch.object(study.screen_mac16, "server", verified),
    ):
        study.run(Path(sys.argv[1]), 2048)
