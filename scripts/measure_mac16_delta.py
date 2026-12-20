"""AX-02 and AX-03. Measure real 1K continuations separately from frozen cold jobs."""

import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import mac16_delta_cases as delta
import measure_agent_32k as study
import screen_mac16
import screen_serial_actions as serial
from agent_32k_cases import KINDS, apply, payload
from check_agent_32k import require, validate_case
from perf_journal import ROOT, save, sha
from screen_quantized_peers import detail, merge_calls

from evoninfer import hardware, memory
from evoninfer import paged_model as pm

LIMIT = 12 << 30
PACK = ROOT / ".build/mixed/expert/evon-00001-of-00002.gguf"


def continuation(client, case, persist):
    """Perform a fresh lookup or edit, verify the receipt, then grade the 1K update."""
    kind = case["kind"]
    cut, length = delta.BOUNDS[kind]
    messages, tools = delta.initial(kind, cut)
    for step in ("action", "receipt", "delta"):
        row = dict(step=step)
        case["calls"].append(row)
        body = payload(kind, messages, tools)
        body["user"] = "increment-" + kind
        text, calls = study.ask(client, body, row)
        row["text"] = text
        row["parts"] = calls
        persist()
        if step == "action":
            require(
                row["finish"] == "tool_calls" and row["cached"] == 0,
                "Expected cold action",
            )
            (call,) = merge_calls(calls)
            fn = call["function"]
            outcome = apply(
                kind,
                fn["name"],
                json.loads(fn["arguments"], object_pairs_hook=delta.unique),
            )
            messages.extend(
                [
                    dict(role="assistant", content=text, tool_calls=[call]),
                    dict(
                        role="tool",
                        tool_call_id=call["id"],
                        name=fn["name"],
                        content=json.dumps(outcome),
                    ),
                ]
            )
        else:
            require(
                not calls and row["finish"] == "stop",
                "Incomplete or unsolicited action",
            )
            if step == "receipt":
                require(
                    json.loads(text, object_pairs_hook=delta.unique) == outcome,
                    "Wrong receipt",
                )
                messages.extend(
                    [
                        dict(role="assistant", content=text),
                        dict(
                            role="user", content=delta.update(kind, length)[0]
                        ),
                    ]
                )
            else:
                delta.verify(kind, text, outcome["receipt"])
                require(
                    row["prompt"] - row["cached"] == 1024, "Wrong increment"
                )
    case["passed"] = True


def run(path, width):
    """Use one isolated process with a fresh owner per job. No retries."""
    host = hardware.identity()
    require(
        not path.exists()
        and width in (2048, 4096)
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and memory.pressure() == 1,
        "Invalid host, width or output",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        width=width,
        pack_sha256=sha(PACK),
        cold=[],
        warm=[],
    )

    def persist():
        save(path, data)

    persist()
    start = time.perf_counter()
    try:
        with (
            patch.dict(
                os.environ,
                SCREEN_MAC16="iq1-compact",
                WEIGHT_ARM="expert",
                MAC16_WIDTH=str(width),
            ),
            screen_mac16.server(
                __file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            data["ready_s"] = time.perf_counter() - start
            require(
                data["startup"]["active"]["prompt_microbatch"] == width,
                "Ignored batch",
            )
            for mode in ("cold", "warm"):
                for kind in KINDS:
                    case = dict(kind=kind, passed=False, calls=[])
                    data[mode].append(case)
                    persist()
                    try:
                        if mode == "cold":
                            study.run_case(client, case, persist)
                            validate_case(case)
                            require(
                                case["calls"][0]["cached"] == 0,
                                "Cold prefix hit",
                            )
                        else:
                            continuation(client, case, persist)
                    except Exception as exc:
                        case.update(passed=False, error=detail(exc))
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    data["guard"] = guard
                    persist()
                    print(
                        width,
                        mode,
                        kind,
                        case["passed"],
                        case.get("error"),
                        [
                            (
                                r.get("prompt"),
                                r.get("cached"),
                                r.get("output"),
                                r.get("wall_s"),
                            )
                            for r in case["calls"]
                        ],
                        flush=True,
                    )
                    require(
                        not guard["blocked"]
                        and 0
                        < guard["peak_bytes"]
                        <= guard["limit_bytes"]
                        == LIMIT
                        and memory.pressure() == 1,
                        "Memory guard",
                    )
    except Exception as exc:
        data["error"] = detail(exc)
        raise
    finally:
        persist()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        width = int(os.environ["MAC16_WIDTH"])
        require(width in (2048, 4096), "Invalid isolated batch")
        with patch.dict(pm.LONG_BATCHES, {pm.COLD_MODE: width}):
            raise SystemExit(serial.worker())
    run(Path(sys.argv[1]), int(sys.argv[2]))
