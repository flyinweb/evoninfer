"""Pair changes in tool selection and JSON arguments on a fixed BFCL V4 slice."""

import hashlib
import json
import time
from pathlib import Path

from bfcl_holdout import REVISION, read_rows, schema
from measure_mac_matrix import main
from measure_paged_agent import sha

from evoninfer import config
from evoninfer.client import calls, tools_for

ROOT = Path(".build/matrix-bfcl")
FILE = "BFCL_v4_multiple.json"
SOURCES = {
    FILE: "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "possible_answer/"
    + FILE: "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
}
TYPES = dict(
    dict="object",
    float="number",
    tuple="array",
    integer="integer",
    array="array",
    boolean="boolean",
    string="string",
    any="string",
)


def equal(actual, expected):
    """Reject booleans masquerading as numbers and keep JSON list order."""
    if type(actual) in (float, int):
        return type(expected) in (float, int) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            equal(x, y) for x, y in zip(actual, expected, strict=True)
        )
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            equal(actual[k], v) for k, v in expected.items()
        )
    return actual == expected


def grade(batch, expected):
    """Allow listed alternatives or defined omissions, with no extra arguments."""
    if len(batch) != 1:
        return "call-count"
    _, name, values = batch[0]
    if name != next(iter(expected)).replace(".", "_"):
        return "function"
    alternatives = next(iter(expected.values()))
    if not isinstance(values, dict) or values.keys() - alternatives.keys():
        return "extra-argument"
    for name, allowed in alternatives.items():
        if name not in values:
            if "" not in allowed:
                return "missing-argument"
        elif not any(equal(values[name], option) for option in allowed):
            return "argument-value"
    return "pass"


def items():
    """Choose every eighth row before inference, preserving the original order."""
    for path, digest in SOURCES.items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError("BFCL V4 data differs from the pinned snapshot.")
    questions, truth = [read_rows(ROOT / path) for path in SOURCES]
    if len(questions) != 200 or len(truth) != 200:
        raise ValueError("Unexpected BFCL row count.")
    for i in range(0, 200, 8):
        item, answer = questions[i], truth[i]
        if item["id"] != answer["id"] or len(answer["ground_truth"]) != 1:
            raise ValueError("Mismatched BFCL cases.")
        functions = [
            dict(
                f,
                name=f["name"].replace(".", "_"),
                parameters=schema(f["parameters"], TYPES),
            )
            for f in item["function"]
        ]
        if len({f["name"] for f in functions}) != len(functions):
            raise ValueError("Tool alias collision.")
        payload = dict(
            model=config.MODEL,
            messages=item["question"][0],
            tools=tools_for(functions),
            user="demo",
            stream=True,
            temperature=0,
            reasoning_effort="off",
            max_tokens=160,
        )
        yield item["id"], payload, answer["ground_truth"][0]


def evaluate(engine, arm, save):
    """Grade the returned JSON without executing external functions."""
    arm["revision"] = REVISION
    for key, payload, expected in items():
        row = dict(
            id=key,
            input_sha256=sha(json.dumps(payload, sort_keys=True).encode()),
            passed=False,
        )
        arm["cases"].append(row)
        start = time.monotonic()
        try:
            engine.guard.check()
            plan = engine.prepare_scoped(payload, "A")
            reply = engine.execute(engine.stream_plan(plan, lambda *_: None))
            choice = reply["choices"][0]
            batch = calls(choice["message"])
            row["answer_sha256"] = sha(
                json.dumps(
                    [(name, args) for _, name, args in batch], sort_keys=True
                ).encode()
            )
            row["reason"] = (
                grade(batch, expected)
                if choice["finish_reason"] == "tool_calls"
                else "no-tool-finish"
            )
            row["passed"] = row["reason"] == "pass"
        except Exception as exc:
            row["reason"] = type(exc).__name__
        row["seconds"] = round(time.monotonic() - start, 5)
        print(arm["variant"], key, row["reason"], flush=True)
        save()


if __name__ == "__main__":
    main(evaluate)
