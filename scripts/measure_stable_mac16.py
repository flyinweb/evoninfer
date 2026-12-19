"""AX-03. Measure uncached requests only after an independent long warmup."""

import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_mac16_delta as study
from agent_32k_cases import payload
from check_agent_32k import require
from measure_thin_metal import BASE, verify
from perf_journal import ROOT

from evoninfer import config, memory

FOLDERS = {"stock": BASE, "mma": ROOT / ".build/thin/mma/llama"}
SERVER = study.screen_mac16.server
RUN_CASE = study.study.run_case


def primer():
    """Use a separate owner, no tools and no scored archive or task content."""
    prompt = "Here is a color list." + " red blue green yellow" * 6950
    prompt += "\nEnd of list. Reply only with the word READY."
    body = payload("primer", [dict(role="user", content=prompt)], [])
    del body["tools"]
    return body


@contextmanager
def stable(driver, tier, target_only, data, **kwargs):
    """Run an independent primer after readiness and before any measured action."""
    name = os.environ["AX03_STABLE"]
    data["variant"] = name
    with tempfile.TemporaryDirectory() as directory:
        marker = Path(directory) / "shape"
        with (
            patch.dict(os.environ, AX03_SHAPE=str(marker)),
            SERVER(driver, tier, target_only, data, **kwargs) as client,
        ):

            def run_case(api, case, persist):
                if "primer" not in data:
                    row = data["primer"] = {}
                    persist()
                    text, calls = study.study.ask(api, primer(), row)
                    row.update(text=text, parts=calls)
                    persist()
                    require(
                        row["finish"] == "stop"
                        and text
                        and not calls
                        and row["cached"] == 0,
                        "Incomplete preconditioning",
                    )
                    require(
                        memory.pressure() == 1,
                        "Memory pressure after preconditioning",
                    )
                    data["primer_finished"] = time.monotonic_ns()
                case["request_started"] = time.monotonic_ns()
                RUN_CASE(api, case, persist)

            with patch.object(study.study, "run_case", run_case):
                yield client
            data["metal_sha256"] = verify(FOLDERS[name], 2048)
            if name == "mma":
                data["sparse_dispatch"] = list(
                    map(int, marker.read_text().split())
                )
                require(
                    data["sparse_dispatch"] == [2048, 2051, 1],
                    "Missing MMA dispatch",
                )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        with (
            patch.object(
                config,
                "paged_dir",
                lambda build: FOLDERS[os.environ["AX03_STABLE"]],
            ),
            patch.dict(study.pm.LONG_BATCHES, {study.pm.COLD_MODE: 2048}),
        ):
            raise SystemExit(study.serial.worker())
    with (
        patch.dict(os.environ, AX03_STABLE=sys.argv[2]),
        patch.object(study, "__file__", __file__),
        patch.object(study.screen_mac16, "server", stable),
    ):
        study.run(Path(sys.argv[1]), 2048)
