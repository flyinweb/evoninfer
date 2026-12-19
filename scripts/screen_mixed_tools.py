"""Compare private Qwen4 weight variants through the same guarded product API."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import screen_mac16
from check_agent_32k import require
from perf_journal import ROOT, save, sha
from screen_quantized_peers import measure

from evoninfer import hardware, memory
from evoninfer.engine import gguf


def worker():
    """Change only the worker's input path. Keep the installed model intact."""
    name = os.environ["WEIGHT_ARM"]
    if name == "control":
        return screen_mac16.worker()
    require(name in {"layer", "expert", "residual"}, "Unknown pack")
    pack = ROOT / ".build/mixed" / name / "evon-00001-of-00002.gguf"
    command = gguf.worker_command

    def use_pack(binary, model, socket_path, context):
        require(
            Path(model).name.endswith("UD-IQ1_S-00001-of-00002.gguf"),
            "Wrong reader",
        )
        return command(binary, str(pack), socket_path, context)

    with patch.object(gguf, "worker_command", use_pack):
        return screen_mac16.worker()


def main(name, output):
    """Record both near-window tasks and all tool cases, even after elimination."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["gpu_cores"] == 38
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1,
        "Host or output",
    )
    data = dict(
        host=host, name=name, options={}, long=[], tools=[], simulated_ram=True
    )
    if name != "control":
        data["pack_sha256"] = sha(
            ROOT / ".build/mixed" / name / "evon-00001-of-00002.gguf"
        )

    def persist():
        save(output, data)

    persist()
    try:
        with (
            patch.dict(os.environ, SCREEN_MAC16="iq1-compact", WEIGHT_ARM=name),
            screen_mac16.server(
                __file__, 16, False, data, expected_draft=False
            ) as client,
        ):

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

            check()
            measure(client, {}, data, persist, check, full=True)
    except Exception as exc:
        data["error"] = str(exc)[:160]
        raise
    finally:
        persist()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    main(sys.argv[1], Path(sys.argv[2]))
