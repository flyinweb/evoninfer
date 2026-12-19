"""AX-03. One preconditioned 2048-only reader for latency and tool quality."""

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_stable_mac16 as warm
import screen_quantized_peers as peers
from build_mma_metal import UPSTREAM, build_reader, overlay
from check_agent_32k import require
from perf_journal import ROOT, save

from evoninfer import config, memory

FOLDER = ROOT / ".build/thin/profile-mma/llama"
WIDTH = 2048


def build():
    """Only full microbatches use matrix attention. Preserve the fallback."""
    base = ROOT / ".build/reader"
    FOLDER.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FOLDER.parent) as folder:
        tmp = Path(folder)
        text = overlay(base / f"llama-{UPSTREAM}.tar.gz")
        condition = "(ne01 == 2048 || ne01 == 1024)"
        require(text.count(condition) == 1, "Unexpected dispatch")
        diff = tmp / "profile.patch"
        diff.write_text(text.replace(condition, "ne01 == 2048"))
        module = build_reader(base, tmp, metal_patch=diff)
        stage = tmp / "stage"
        shutil.copytree(warm.BASE, stage, symlinks=True)
        shutil.copy2(module, stage / module.name)
        stage.rename(FOLDER)


def run(output):
    """Count latency and first-call correctness in a single service process."""

    @contextmanager
    def server(driver, tier, target_only, data, **kwargs):
        with warm.stable(driver, tier, target_only, data, **kwargs) as client:
            yield client
            shape = Path(os.environ["AX03_SHAPE"])
            data["sparse_dispatch"] = list(map(int, shape.read_text().split()))
            require(
                data["sparse_dispatch"] == [WIDTH, 2051, 1],
                "Missing full matrix dispatch",
            )
            data["tools"] = []

            def check():
                guard = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == 12 << 30
                    and memory.pressure() == 1,
                    "Memory guard",
                )

            # The two long cases have already run under the steady-service timer.
            with patch.object(peers, "KINDS", ()):
                warm.study.serial.fields.measure(
                    client,
                    {},
                    data,
                    lambda: save(output, data),
                    check,
                    full=True,
                )

    with (
        patch.dict(os.environ, AX03_STABLE="profile-mma"),
        patch.dict(warm.FOLDERS, {"profile-mma": FOLDER}),
        patch.object(warm.study, "__file__", __file__),
        patch.object(warm.study.screen_mac16, "server", server),
    ):
        warm.study.run(output, WIDTH)


if __name__ == "__main__":
    if sys.argv[1] == "--build":
        build()
    elif sys.argv[1] == "--worker":
        pm = warm.study.pm
        with (
            patch.object(config, "paged_dir", lambda build: FOLDER),
            patch.dict(pm.LONG_BATCHES, {pm.COLD_MODE: WIDTH}),
        ):
            raise SystemExit(warm.study.serial.worker())
    else:
        run(Path(sys.argv[1]))
