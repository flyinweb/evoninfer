"""Probe routed GPU command spans at balanced positions within two cold prompts."""

import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac16_spans as spans
from check_agent_32k import require
from perf_journal import ROOT, save

from evoninfer import config, hardware, memory, paged_model

FOLDER = ROOT / ".build/thin/routed/llama"


def run(output):
    """One private server. The module alternates splits only at 2,048 tokens."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and memory.pressure() == 1,
        "Host, pressure or output mismatch",
    )
    arm = dict(
        tier=16,
        simulated_ram=True,
        experimental_window=True,
        control=False,
        cases=[],
    )
    result = dict(host=host, arm=arm)

    def persist():
        save(output, result)

    persist()
    try:
        with (
            patch.object(spans, "MODULE_DIR", FOLDER),
            patch.object(spans, "__file__", __file__),
        ):
            spans.gather(arm, host, persist)
    except Exception as exc:
        arm["error"] = str(exc)[:180]
        persist()
        raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.argv.extend(["--gguf-prefill", paged_model.COLD_MODE])
        with patch.object(config, "paged_dir", lambda build: FOLDER):
            raise SystemExit(spans.study.worker())
    run(Path(sys.argv[1]))
