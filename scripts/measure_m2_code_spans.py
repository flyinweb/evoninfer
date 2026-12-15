"""Compare target-verified span routing against the ordinary agent decode policy."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from copy import deepcopy
from itertools import permutations
from pathlib import Path

from measure_m2_shard_layout import verify_models
from perf_journal import save

from evoninfer import config, telemetry
from evoninfer.engine.load import create
from evoninfer.instance import model_lease

FUNCTION = """```python
def calculate_total(items):
    subtotal = sum(item.price * item.quantity for item in items)
    tax_amount = subtotal * 0.07
    return round(subtotal + tax_amount, 2)
```"""
EDIT = "Replace 0.07 with 0.09. Output only the complete Python code block including its original fences. Preserve everything else."


def cases():
    """Keep the expected edit independent of the worker output."""
    repeat = "Repeat this Python function verbatim including its code fences. Output only this code block."
    updated = FUNCTION.replace("0.07", "0.09")
    for label, instruction, expected in (
        ("copy", repeat, FUNCTION),
        ("edit", EDIT, updated),
    ):
        yield (
            label,
            {
                "messages": [
                    {"role": "user", "content": instruction + "\n" + FUNCTION}
                ]
            },
            expected,
        )
    yield (
        "read-edit",
        {
            "messages": [
                {"role": "user", "content": "Read totals.py. " + EDIT},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "read_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"totals.py"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "read_1", "content": FUNCTION},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read the requested file as a fenced code block.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
        },
        updated,
    )


def file_cases():
    """Change the requested work while keeping the same file and read schema."""
    original = next(sample for sample in cases() if sample[0] == "read-edit")
    yield original
    for name, instruction, expected in (
        (
            "read-rename",
            "Rename the local variable subtotal to net_amount everywhere. Output only the complete Python code block including its original fences. Preserve everything else.",
            FUNCTION.replace("subtotal", "net_amount"),
        ),
        (
            "read-rate",
            "What decimal tax rate is used? Output only the decimal number.",
            "0.07",
        ),
    ):
        inputs = deepcopy(original[1])
        inputs["messages"][0]["content"] = "Read totals.py. " + instruction
        yield name, inputs, expected


def digest(text):
    """Fingerprint a rendered prompt or reply without retaining its contents."""
    return hashlib.sha256(text.encode()).hexdigest()


def request(pool, sample, arm, number):
    """Time one fresh conversation and grade its streamed answer."""
    name, inputs, expected = sample
    payload = dict(
        inputs,
        model=config.MODEL,
        user=f"span-{number}",
        stream=True,
        temperature=0,
        reasoning_effort="off",
        max_tokens=112,
    )
    if arm == "control":
        payload["nanoattention_options"] = {"lookup_width": 0}
    elif arm == "draft":
        payload["nanoattention_options"] = {"lookup_width": 0, "verify_cap": 0}
    elif arm == "indexed":
        payload["nanoattention_options"] = {"lookup_width": 16}
    chunks = []
    start = time.perf_counter()
    plan = pool.stream_plan(
        pool.prepare(payload), lambda field, text: chunks.append(text)
    )
    reply = pool.execute(plan)
    wall = time.perf_counter() - start
    choice = reply["choices"][0]
    text = choice["message"].get("content") or ""
    native = reply["nanoattention"]
    return dict(
        case=name,
        arm=arm,
        wall_seconds=wall,
        input_sha256=digest(json.dumps(plan[1]["ids"])),
        output_sha256=digest(text),
        expected_sha256=digest(expected),
        options=plan[1]["decode_options"],
        finish=choice["finish_reason"],
        correct=text.strip() == expected
        and "".join(chunks) == text
        and choice["finish_reason"] == "stop",
        output_tokens=reply["usage"]["completion_tokens"],
        native={k: native[k] for k in telemetry.COUNTERS if k in native},
    )


def main():
    """Verify the checkpoints and retain every warmup and crossover call."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--file-ablation", action="store_true")
    args = parser.parse_args()
    output = args.output
    order = ("control", "indexed")
    samples = list(cases())
    orders = [order[::-1], order, order[::-1], order, order[::-1]]
    if args.file_ablation:
        order = ("control", "draft", "indexed")
        samples = list(file_cases())
        orders = [order, *permutations(order)]
    target, draft = config.model_path("target"), config.model_path("draft")
    report = {"verified_models": False, "rows": []}
    save(output, report)
    with model_lease(target), tempfile.TemporaryDirectory() as home:
        verify_models(target, draft)
        report["verified_models"] = True
        for key in list(os.environ):
            if key.startswith(
                ("NANO_", "NANOATTENTION_", "EVONINFER_", "EVON_M2_")
            ):
                del os.environ[key]
        os.environ.update(
            EVONINFER_HOME=home,
            NANO_TARGET_DIR=str(target),
            NANO_DRAFT_DIR=str(draft),
            EVONINFER_SEMANTIC_PREFIX="1",
            EVONINFER_CONTINUATION_REPAIR="1",
            EVONINFER_REQUEST_PROPOSALS="1",
            NANO_DFLASH_FIRST_TOOL_EXACT="1",
        )
        pool = create(16384, 128, "off", 1)
        try:
            for cycle, sequence in enumerate(orders):
                for sample in samples:
                    for arm in sequence:
                        row = dict(
                            case=sample[0],
                            arm=arm,
                            cycle=cycle,
                            warmup=cycle == 0,
                        )
                        report["rows"].append(row)
                        try:
                            row.update(
                                request(pool, sample, arm, len(report["rows"]))
                            )
                        except Exception as exc:
                            row["error"] = type(exc).__name__
                            raise
                        finally:
                            save(output, report)
                    print(
                        cycle,
                        sample[0],
                        [
                            r["correct"]
                            for r in report["rows"][-len(sequence) :]
                        ],
                        flush=True,
                    )
        finally:
            pool.close()


if __name__ == "__main__":
    main()
