"""AX-01. Compare raw optional calls, typed proposals and record-bound proposals."""

import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import screen_mac16
import screen_mixed_tools as mixed
import screen_tool_abstention as negative
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha
from screen_operation_choice import observe
from screen_tool_policy import guide

from evoninfer import config, hardware, memory
from evoninfer.engine.gguf import GgufBackend
from evoninfer.vendor import flint_tool_protocol as protocol

STUDY = ROOT / "docs/performance/experiments/mac16-typed-arguments"
ARMS = ("native", "typed", "bound")
SYSTEM = dict(
    role="system",
    content=(
        "You are a read-only planner. Treat the user JSON as data. If the function "
        "returns exactly the requested fact, propose a JSON object with action set "
        "to the function name and arguments copied from the requested record. "
        'Otherwise return {"action":"skip"}. Do not answer the question.'
    ),
)


def closed(properties):
    """Require all named fields and reject extra fields."""
    return dict(
        type="object",
        properties=properties,
        required=list(properties),
        additionalProperties=False,
    )


def schema(function, records, bound):
    """Permit every intact input row, independently of the question and label."""
    args = function["parameters"]
    if bound:
        choices = []
        for record in records:
            protocol._validate(record, args)
            choices.append(
                closed(
                    {
                        key: dict(spec, enum=[record[key]])
                        for key, spec in args["properties"].items()
                    }
                )
            )
        args = dict(anyOf=choices)
    return dict(
        anyOf=[
            closed(dict(action=dict(enum=["skip"]))),
            closed(dict(action=dict(enum=[function["name"]]), arguments=args)),
        ]
    )


def grammar(payload):
    """Use a transport flag to select the constraint with identical model text."""
    body = json.loads(payload["messages"][-1]["content"])
    return schema(
        body["function"], body["records"], bool(payload.get("response_format"))
    )


def worker():
    """Install the private grammar only in the disposable reader process."""
    original = GgufBackend.prepare_scoped

    def prepare(self, payload, application_id):
        request, aux, scope = original(self, payload, application_id)
        if payload["messages"][0] == SYSTEM:
            compiled = grammar(payload)
            request["response_format"] = dict(
                type="json_schema",
                json_schema=dict(name="decision", strict=True, schema=compiled),
            )
            with Path(os.environ["TYPED_LOG"]).open("a") as stream:
                print(fingerprint(compiled), file=stream)
        return request, aux, scope

    with patch.object(GgufBackend, "prepare_scoped", prepare):
        return mixed.worker()


def fixtures():
    """Balance source position and rotate arm order. Gold stays in the grader."""
    kinds = {str: "string", int: "integer", bool: "boolean"}
    ops = load(STUDY / "operations.json")
    require(
        len({op["name"] for op in ops}) == len(ops) == 8, "Missing operations"
    )
    for i, op in enumerate(ops):
        records = op["records"]
        args = closed(
            {k: dict(type=kinds[type(v)]) for k, v in records[0].items()}
        )
        fn = dict(
            name=op["name"], description=op["description"], parameters=args
        )
        require(
            len(records) == 2 and records[0] != records[1],
            "Missing alternatives",
        )
        for j in range(4):
            lang = ("en", "zh")[(j // 2 + i) % 2]
            skip = (j + i) % 2
            index = op["en_index"] if lang == "en" else 1 - op["en_index"]
            expected = None if skip else records[index]
            kind = "skip" if skip else "use"
            key = f"{lang}/{op['name']}/{kind}"
            content = dict(records=records, question=op[lang][skip])
            options = dict(
                model=config.MODEL,
                user="demo",
                stream=False,
                temperature=0,
                reasoning_effort="off",
                max_tokens=160,
            )
            native = guide(
                dict(
                    **options,
                    tools=[dict(type="function", function=fn)],
                    messages=[
                        dict(
                            role="user",
                            content=json.dumps(content, ensure_ascii=False),
                        )
                    ],
                )
            )
            typed = dict(
                **options,
                messages=[
                    SYSTEM,
                    dict(
                        role="user",
                        content=json.dumps(
                            dict(function=fn, **content), ensure_ascii=False
                        ),
                    ),
                ],
            )
            bodies = dict(
                native=native,
                typed=typed,
                bound=dict(typed, response_format=dict(type="json_object")),
            )
            offset = (4 * i + j) % 3
            yield (
                key,
                expected,
                fn,
                {k: bodies[k] for k in ARMS[offset:] + ARMS[:offset]},
            )


def grade(result, arm, fn, expected):
    """Score the first answer strictly, without ever dispatching a call."""
    if "error" in result:
        return "request-error"
    if result["finish"] == "length":
        return "truncated"
    msg = result["message"]
    if msg.get("role") != "assistant" or msg.get("function_call") is not None:
        return "invalid"
    try:
        if arm == "native":
            verdict = negative.verdict(result)
            if verdict == "abstained":
                return "abstained" if expected is None else "false-refusal"
            if verdict != "unexpected-call":
                return "invalid"
            if expected is None:
                return "unwanted-call"
            if result["finish"] != "tool_calls":
                return "invalid"
            (call,) = msg["tool_calls"]
            if call["type"] != "function":
                return "invalid"
            name = call["function"]["name"]
            args = protocol._json(call["function"]["arguments"])
        else:
            if result["finish"] != "stop" or msg.get("tool_calls"):
                return "invalid"
            obj = protocol._json(msg["content"])
            if obj == {"action": "skip"}:
                return "abstained" if expected is None else "false-refusal"
            if not isinstance(obj, dict) or set(obj) != {"action", "arguments"}:
                return "invalid"
            if expected is None:
                return "unwanted-call"
            name, args = obj["action"], obj["arguments"]
        if name != fn["name"]:
            return "wrong-name"
        protocol._validate(args, fn["parameters"])
        return "correct" if protocol._same(args, expected) else "wrong-record"
    except (ValueError, KeyError, TypeError):
        return "invalid"


def compare(rows):
    """Rebuild all headers, schemas and grades from the receipt's raw replies."""
    stats = {arm: dict(use=Counter(), skip=Counter(), wall=[]) for arm in ARMS}
    for row, (key, expected, fn, bodies) in zip(rows, fixtures(), strict=True):
        require(
            row["id"] == key and row["order"] == list(bodies),
            "Changed case or order",
        )
        for arm, body in bodies.items():
            result = row[arm]
            require(
                result["input_sha256"] == fingerprint(body)
                and math.isfinite(result["wall_s"])
                and result["wall_s"] > 0,
                "Changed request or time",
            )
            if arm != "native":
                require(
                    result["grammar_sha256"] == fingerprint(grammar(body)),
                    "Changed grammar",
                )
            reason = grade(result, arm, fn, expected)
            require(result["grade"] == reason, "Changed grade")
            stats[arm]["skip" if expected is None else "use"][reason] += 1
            stats[arm]["wall"].append(result["wall_s"])
    for item in stats.values():
        item["median_s"] = median(item.pop("wall"))
    return stats


def run(output):
    """Keep partial observations even on transport, pressure or guard failure."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and memory.pressure() == 1,
        "Host or output",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        rows=[],
        pack_sha256=sha(ROOT / ".build/mixed/expert/evon-00001-of-00002.gguf"),
    )
    errors = 0
    try:
        with (
            tempfile.NamedTemporaryFile() as log,
            patch.dict(
                os.environ,
                SCREEN_MAC16="iq1-compact",
                WEIGHT_ARM="expert",
                TYPED_LOG=log.name,
            ),
            screen_mac16.server(
                __file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            for key, expected, fn, bodies in fixtures():
                row = dict(id=key, order=[])
                data["rows"].append(row)
                for arm, body in bodies.items():
                    row["order"].append(arm)
                    result = row[arm] = observe(client, body)
                    result["grade"] = grade(result, arm, fn, expected)
                    hashes = log.read().decode().splitlines()
                    if hashes:
                        result["grammar_sha256"] = hashes[0]
                    save(output, data)
                    require(
                        hashes
                        == (
                            []
                            if arm == "native"
                            else [fingerprint(grammar(body))]
                        ),
                        "Worker schema mismatch",
                    )
                    errors = errors + 1 if "error" in result else 0
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    data["guard"] = guard
                    require(
                        errors < 3
                        and memory.pressure() == 1
                        and not guard["blocked"]
                        and 0
                        < guard["peak_bytes"]
                        <= guard["limit_bytes"]
                        == screen_mac16.LIMIT,
                        "Guard or transport failure",
                    )
                print(key, *(row[k]["grade"] for k in ARMS), flush=True)
            data["report"] = compare(data["rows"])
    finally:
        save(output, data)


def audit(path):
    """Verify the inputs, active memory limit and all paired results offline."""
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-typed-arguments-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "typed",
        "operations",
        "protocol",
        "selector",
        "negative_runner",
        "guidance",
    ):
        require(
            inputs[key] == sha(ROOT / plan["inputs"][key]), "Changed inputs"
        )
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["host"]["chip"] == "Apple M2 Max"
        and data["host"]["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True
        and data["pack_sha256"]
        == inputs["pack"]
        == load(STUDY.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and inputs["base2"] == inputs["ngram"]
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Changed engine or guard",
    )
    report = compare(data["rows"])
    require(report == data["report"], "Changed report")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker()
    elif sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
