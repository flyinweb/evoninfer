"""Compare the same private IQ1 reader with Metal completion timing off and on."""

import base64
import os
import sys
import tempfile
import zlib
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS
from check_agent_32k import require, validate_arm, validate_case
from measure_thin_metal import verify
from perf_journal import ROOT, save

from evoninfer import config, hardware, memory, paged_model

MODULE_DIR = ROOT / ".build/thin/spans/llama"


def gather(arm, host, persist):
    """Slice the completion stream around the first request, excluding self-check."""
    enabled = not arm["control"]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "ranges"
        path.touch(mode=0o600)
        with (
            patch.object(study, "__file__", __file__),
            patch.dict(
                os.environ, EVON_GRAPH_TRACE=str(path) if enabled else ""
            ),
            study.server(16, False, arm) as client,
        ):
            arm["module_sha256"] = verify(MODULE_DIR, 2048)
            for kind in KINDS:
                require(memory.pressure() == 1, "Pressure before task")
                case = dict(kind=kind, passed=False, calls=[])
                arm["cases"].append(case)
                persist()
                start = path.stat().st_size

                def progress(case=case, start=start):
                    if len(case["calls"]) == 1 and "ranges" not in case:
                        with path.open("rb") as stream:
                            stream.seek(start)
                            raw = stream.read()
                        case["ranges"] = base64.b64encode(
                            zlib.compress(raw)
                        ).decode()
                        case["trace_bytes"] = len(raw)
                    persist()

                try:
                    study.run_case(client, case, progress)
                    validate_case(case)
                    first = case["calls"][0]
                    require(first["cached"] == 0, "Warm start")
                    require(
                        bool(case["trace_bytes"]) == enabled, "Trace mismatch"
                    )
                    print(
                        enabled,
                        kind,
                        first["prefill_s"],
                        case["trace_bytes"],
                        flush=True,
                    )
                finally:
                    arm["guard"] = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    persist()
                require(
                    not arm["guard"]["blocked"] and memory.pressure() == 1,
                    "Memory pressure",
                )
            validate_arm(arm, host)


def run(path, order):
    """Use a fresh process for each arm, with one slot and no speculative worker."""
    host = hardware.identity()
    require(
        not path.exists()
        and order in ("ab", "ba")
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38,
        "Host, order or path mismatch",
    )
    result = dict(host=host, order=order, arms=[])

    def persist():
        save(path, result)

    for label in order:
        arm = dict(
            tier=16,
            simulated_ram=True,
            experimental_window=True,
            control=label == "a",
            cases=[],
        )
        result["arms"].append(arm)
        persist()
        try:
            require(memory.pressure() == 1, "Pressure before launch")
            gather(arm, host, persist)
        except Exception as exc:
            arm["error"] = str(exc)[:180]
            persist()
            raise
    require(
        len({a["module_sha256"] for a in result["arms"]}) == 1, "Module changed"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.argv.extend(["--gguf-prefill", paged_model.COLD_MODE])
        with patch.object(config, "paged_dir", lambda build: MODULE_DIR):
            raise SystemExit(study.worker())
    run(Path(sys.argv[1]), sys.argv[2])
