"""Regrade cold jobs and exact 1K continuations without trusting headline rates."""

import json
import math
import sys
from pathlib import Path

import mac16_delta_cases as delta
from agent_32k_cases import (
    KINDS,
    MIN_INPUT,
    RESERVE,
    WINDOW,
    apply,
    fingerprint,
    payload,
)
from check_agent_32k import require, validate_case
from perf_journal import ROOT, load, read_plan, read_receipt, sha
from screen_splash import merge_calls


def warm(case):
    """Replay the conversation and independently bind each turn to its request."""
    kind = case["kind"]
    cut, length = delta.BOUNDS[kind]
    messages, tools = delta.initial(kind, cut)
    require(case["passed"] is True and "error" not in case, "Failed warm case")
    available = 0
    for step, row in zip(
        ("action", "receipt", "delta"), case["calls"], strict=True
    ):
        body = dict(payload(kind, messages, tools), user="increment-" + kind)
        require(
            row["step"] == step
            and row["input_sha256"] == fingerprint(body)
            and row["done"] is True
            and row["reserve"] == RESERVE
            and type(row["prompt"]) is int
            and MIN_INPUT <= row["prompt"] <= WINDOW - RESERVE
            and type(row["output"]) is int
            and 0 < row["output"] <= RESERVE
            and type(row["cached"]) is int
            and 0 <= row["cached"] <= available
            and row["cached"] < row["prompt"]
            and math.isfinite(row["wall_s"])
            and 0 < row["first_visible_s"] <= row["wall_s"]
            and 0 < row["prefill_s"] <= row["wall_s"]
            and 0 < row["decode_s"] <= row["wall_s"],
            "Changed request, budget, incomplete stream or invalid timing",
        )
        available = row["prompt"] + row["output"]
        text = row["text"]
        if step == "action":
            require(
                row["finish"] == "tool_calls"
                and row["cached"] == 0
                and row["prompt"] == 27502,
                "Wrong initial state",
            )
            (call,) = merge_calls(row["parts"])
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
                row["finish"] == "stop"
                and not row["parts"]
                and row["cached"] >= 27502,
                "Unexpected action or cache miss",
            )
            if step == "receipt":
                require(
                    json.loads(text, object_pairs_hook=delta.unique) == outcome,
                    "Invalid receipt",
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
                    row["prompt"] - row["cached"] == 1024, "Increment is not 1K"
                )
    return dict(
        prompt=row["prompt"],
        cached=row["cached"],
        new_input=1024,
        output=row["output"],
        wall_s=row["wall_s"],
        prefill_s=row["prefill_s"],
        first_visible_s=row["first_visible_s"],
        output_per_s=row["output"] / row["wall_s"],
        decode_per_s=(row["output"] - 1) / row["decode_s"],
    )


def audit(path):
    """Bind all tasks to a single process and model with independent quality gates."""
    directory = path.parent.parent
    plan = read_plan(directory)
    status, digest = read_receipt(path, plan, sha(directory / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    hashes = receipt["inputs_sha256"]
    width = data["width"]
    require(
        status == "complete"
        and digest
        and "error" not in data
        and plan["workload"] == "mac16-delta-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_mac16_delta.py",
            "{output}",
            str(width),
        ]
        and width in (2048, 4096)
        and all(
            hashes[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "runner",
                "delta",
                "serial",
                "grade",
                "agent_32k_cases.py",
                "merge",
                "reference",
            )
        )
        and data["pack_sha256"]
        == hashes["pack"]
        == load(directory.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and hashes["ngram"] == hashes["base2"],
        "Model or workload mismatch",
    )
    return grade_execution(data, receipt)


def grade_execution(data, receipt):
    """Recompute cold and warm metrics after the caller verifies provenance."""
    width = data["width"]
    host = data["host"]
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        host == receipt["hardware"]
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and data["simulated_ram"] is True
        and data["startup"]["hardware"] == dict(host, ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and active["prompt_microbatch"] == width
        and active["context"] == WINDOW
        and active["slots"] == 1
        and active["max_tokens"] == RESERVE
        and active["engine_provider"] == "llama-cpp"
        and active["compact_prefill"]
        and active["ple_cache_mib"] == 64
        and not active["dflash"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30
        and not guard["blocked"]
        and math.isfinite(data["ready_s"])
        and data["ready_s"] > 0,
        "Invalid hardware, guard or runtime",
    )
    for key in ("cold", "warm"):
        require(
            [c["kind"] for c in data[key]] == list(KINDS), "Missing workload"
        )
    cold = {}
    for case in data["cold"]:
        result = validate_case(case)
        row = case["calls"][0]
        require(
            row["cached"] == 0
            and row["prompt"] == {"agent": 27703, "code": 27761}[case["kind"]]
            and 0 < row["prefill_s"] <= row["wall_s"],
            "Expected cold prompt",
        )
        cold[case["kind"]] = dict(
            result,
            prompt=row["prompt"],
            prefill_s=row["prefill_s"],
            first_visible_s=row["first_visible_s"],
        )
    increments = {c["kind"]: warm(c) for c in data["warm"]}
    launch = data["ready_s"] + cold["agent"]["first_s"]
    return dict(
        width=width,
        peak_bytes=guard["peak_bytes"],
        service_ready_s=data["ready_s"],
        launch_to_first_action_s=launch,
        launch_pass=launch < 40,
        cold=cold,
        cold_pass=all(c["first_s"] < 40 for c in cold.values()),
        warm=increments,
        warm_pass=all(c["output_per_s"] > 30 for c in increments.values()),
        product_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
