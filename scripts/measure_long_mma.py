"""AX-03. Keep 1K updates on stock Metal and use larger cold batches."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import measure_stable_mac16 as warm
from check_agent_32k import require
from measure_thin_metal import verify
from perf_journal import ROOT

from evoninfer import config

FOLDER = ROOT / ".build/thin/long-mma/llama"
WIDTH = 4096


def run(path):
    """Bind the actual model process and its dispatch marker outside timing."""
    marker = []

    def verified(folder, _legacy_width):
        shape = Path(os.environ["AX03_SHAPE"])
        marker.extend(map(int, shape.read_text().split()))
        require(
            marker == [WIDTH, 2051, 1], "Expected a large single-SIMD dispatch"
        )
        return verify(folder, WIDTH)

    def server(driver, tier, target_only, data, **opts):
        data["sparse_dispatch"] = marker
        return warm.stable(driver, tier, target_only, data, **opts)

    with (
        patch.dict(os.environ, AX03_STABLE="long-mma"),
        patch.dict(warm.FOLDERS, {"long-mma": FOLDER}),
        patch.object(warm, "verify", verified),
        patch.object(warm.study, "__file__", __file__),
        patch.object(warm.study.screen_mac16, "server", server),
    ):
        warm.study.run(path, WIDTH)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        pm = warm.study.pm
        with (
            patch.object(config, "paged_dir", lambda build: FOLDER),
            patch.dict(pm.LONG_BATCHES, {pm.COLD_MODE: WIDTH}),
        ):
            raise SystemExit(warm.study.serial.worker())
    run(Path(sys.argv[1]))
