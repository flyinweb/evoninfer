"""Measure fresh tool calls after 1024 new tokens in an isolated steady service."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import mac16_delta_cases as delta
import mac16_short_action as short
import measure_stable_mac16 as warm
from agent_32k_cases import KINDS, apply, fingerprint, payload
from check_agent_32k import require
from perf_journal import save, sha
from screen_quantized_peers import detail

from evoninfer import hardware, memory


def conversation(kind):
    """Share the frozen turns between live inference and offline replay."""
    messages, tools = delta.initial(kind, delta.BOUNDS[kind][0])
    available = 0
    for step in ("action", "receipt", "short"):
        body = dict(payload(kind, messages, tools), user="increment-" + kind)
        digest = fingerprint(body)
        row = yield step, body
        require(
            row["step"] == step
            and row["input_sha256"] == digest
            and row["done"] is True
            and row["reserve"] == 4096
            and 27500 <= row["prompt"] <= 28672
            and 0 < row["output"] <= 4096
            and 0 <= row["cached"] <= available
            and row["cached"] < row["prompt"]
            and 0 < row["first_visible_s"] <= row["wall_s"] < 600
            and 0 < row["decode_s"] <= row["wall_s"]
            and 0 < row["prefill_s"] <= row["wall_s"],
            "Request or stream mismatch",
        )
        available = row["prompt"] + row["output"]
        if step == "action":
            require(
                row["prompt"] == 27502 and row["cached"] == 0, "Initial history"
            )
            call, name, args = short.action(row)
            observation = apply(kind, name, args)
            messages.extend(
                [
                    dict(role="assistant", content="", tool_calls=[call]),
                    dict(
                        role="tool",
                        tool_call_id=call["id"],
                        name=name,
                        content=json.dumps(observation),
                    ),
                ]
            )
        elif step == "receipt":
            require(
                row["finish"] == "stop"
                and row["cached"] >= 27502
                and not row["parts"]
                and json.loads(row["text"], object_pairs_hook=delta.unique)
                == observation,
                "Invalid receipt",
            )
            messages.extend(
                [
                    dict(role="assistant", content=row["text"]),
                    dict(
                        role="user",
                        content=short.update(kind, short.LENGTHS[kind]),
                    ),
                ]
            )
        else:
            require(
                row["cached"] >= 27502
                and row["prompt"] - row["cached"] == 1024,
                "Wrong increment",
            )
            _, name, args = short.action(row)
            return short.execute(kind, name, args)


def drive(kind, send):
    """Complete exactly three requests without retry or output repair."""
    state = conversation(kind)
    step, body = next(state)
    for index in range(3):
        row = send(step, body)
        try:
            step, body = state.send(row)
        except StopIteration as finished:
            require(index == 2 and finished.value, "Missing tool receipt")
            return finished.value
    raise ValueError("Unexpected extra request")


def job(client, case, persist):
    """Keep partial frames even when the request or grading fails."""

    def send(step, body):
        row = dict(step=step)
        case["calls"].append(row)
        try:
            text, parts = warm.study.study.ask(client, body, row)
            row.update(text=text, parts=parts)
            return row
        finally:
            persist()

    case["observation"] = drive(case["kind"], send)
    case["passed"] = True


def run(path):
    """Serve the frozen stock expert reader and keep the model local."""
    host = hardware.identity()
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and memory.pressure() == 1,
        "Host or pressure",
    )
    data = dict(
        host=host, simulated_ram=True, cold=[], pack_sha256=sha(warm.study.PACK)
    )

    def persist():
        save(path, data)

    persist()
    try:
        with (
            patch.dict(
                os.environ,
                AX03_STABLE="stock",
                SCREEN_MAC16="iq1-compact",
                WEIGHT_ARM="expert",
            ),
            patch.object(warm, "RUN_CASE", job),
            warm.stable(
                warm.__file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            for kind in KINDS:
                case = dict(kind=kind, passed=False, calls=[])
                data["cold"].append(case)
                try:
                    warm.study.study.run_case(client, case, persist)
                except Exception as exc:
                    case["error"] = detail(exc)
                guard = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                persist()
                print(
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
                    guard["limit_bytes"] == 12 << 30
                    and 0 < guard["peak_bytes"] <= guard["limit_bytes"]
                    and not guard["blocked"]
                    and memory.pressure() == 1,
                    "Memory guard",
                )
                require("primer_finished" in data, "Incomplete preconditioning")
    except Exception as exc:
        data["error"] = detail(exc)
        raise
    finally:
        persist()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
