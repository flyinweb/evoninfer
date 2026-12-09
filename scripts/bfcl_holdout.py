"""Run fixed BFCL V4 multi-turn cases in the official local state simulators."""

import argparse
import hashlib
import json
import random
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

from evoninfer import config
from evoninfer.client import Client, calls, tool_result, tools_for

REVISION = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
CASE_IDS = (82, 93, 105, 110, 164, 173)
SIMULATORS = {"TicketAPI", "TradingBot", "TravelAPI", "VehicleControlAPI"}


def read_rows(path):
    """Load upstream's line-oriented JSON fixtures."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def schema(node, types):
    """Convert only the BFCL type vocabulary in a function schema."""
    result = dict(node)
    if "type" in result:
        result["type"] = types[result["type"]]
    if "properties" in result:
        result["properties"] = {
            name: schema(spec, types)
            for name, spec in result["properties"].items()
        }
    if "items" in result:
        result["items"] = schema(result["items"], types)
    return result


def expressions_for(batch, allowed):
    """Construct official simulator calls solely from declared names and JSON values."""
    expressions, positions = [], []
    observations = [
        "Tool validation error: unknown function or argument."
    ] * len(batch)
    for index, (_, name, args) in enumerate(batch):
        if (
            name not in allowed
            or not name.isidentifier()
            or not isinstance(args, dict)
            or not all(
                key.isidentifier() and key in allowed[name] for key in args
            )
        ):
            continue
        arguments = ", ".join(f"{key}={value!r}" for key, value in args.items())
        expressions.append(f"{name}({arguments})")
        positions.append(index)
    return expressions, positions, observations


def failed_turn(result, journey, oracle):
    """Locate the official grader's first failure and list the public tool names."""
    executions = result.get("execution_result") or result.get(
        "details", {}
    ).get("execution_result")
    matched = re.search(r"for turn (\d+)", result.get("error_message", ""))
    if matched:
        index = int(matched[1])
    elif isinstance(executions, list) and executions:
        index = len(executions) - 1
    else:
        return None
    if not 0 <= index < min(len(journey), len(oracle)):
        return None
    return {
        "user_turn": index + 1,
        "observed_tools": [
            [call.partition("(")[0] for call in step] for step in journey[index]
        ],
        "reference_tools": [call.partition("(")[0] for call in oracle[index]],
    }


def evaluate(row, oracle, functions, client, simulate, grade):
    """Keep each conversation and the official evaluator in a fresh simulation scope."""
    history, journey = [], []
    allowed = {
        f["name"]: set(f["parameters"].get("properties", {})) for f in functions
    }
    tools = tools_for(functions)
    scope = secrets.token_hex(12)
    random.seed(42)
    for user_turn in row["question"]:
        history.extend(user_turn)
        steps = []
        journey.append(steps)
        for _ in range(20):
            reply = client.turn(history, tools, cap=4096)
            history.append(reply)
            batch = calls(reply)
            if not batch:
                steps.append([])
                break
            expressions, positions, observations = expressions_for(
                batch, allowed
            )
            if expressions:
                output, _ = simulate(
                    expressions,
                    row["initial_config"],
                    row["involved_classes"],
                    scope,
                    row["id"],
                )
                for i, value in zip(positions, output, strict=True):
                    observations[i] = value
            steps.append(expressions)
            for (cid, name, _), value in zip(batch, observations, strict=True):
                history.append(tool_result(cid, name, value))
        else:
            return False, "Tool step limit reached", {"user_turn": len(journey)}
    result = grade(journey, oracle, row, "multi_turn_base", scope)
    return (
        bool(result["valid"]),
        result.get("error_type", ""),
        failed_turn(result, journey, oracle),
    )


def main():
    """Exercise six published rows and write bounded evidence after every case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout", type=Path, required=True, help="Pinned gorilla checkout"
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--effort", choices=("off", "low"), default="off")
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        parser.error("Expected Gorilla revision " + REVISION)
    tree = args.checkout.resolve() / "berkeley-function-call-leaderboard"
    sys.path.insert(0, str(tree))
    from bfcl_eval.constants.executable_backend_config import (
        MULTI_TURN_FUNC_DOC_FILE_MAPPING,
    )
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker,
    )
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
        execute_multi_turn_func_call,
    )

    data = tree / "bfcl_eval/data"
    file = "BFCL_v4_multi_turn_base.json"
    inputs = read_rows(data / file)
    answers = {
        r["id"]: r["ground_truth"]
        for r in read_rows(data / "possible_answer" / file)
    }
    cases = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for index in CASE_IDS:
        row = inputs[index]
        if not set(row["involved_classes"]) <= SIMULATORS:
            raise ValueError(
                "Fixture requests a simulator outside this evaluation"
            )
        functions = []
        for name in row["involved_classes"]:
            source = (
                data
                / "multi_turn_func_doc"
                / MULTI_TURN_FUNC_DOC_FILE_MAPPING[name]
            )
            for item in read_rows(source):
                functions.append(
                    dict(
                        item,
                        parameters=schema(
                            item["parameters"], GORILLA_TO_OPENAPI
                        ),
                    )
                )
        client = Client(
            args.url,
            config.api_key(),
            "bfcl-" + secrets.token_hex(12),
            effort=args.effort,
        )
        started = time.monotonic()
        try:
            valid, detail, location = evaluate(
                row,
                answers[row["id"]],
                functions,
                client,
                execute_multi_turn_func_call,
                multi_turn_checker,
            )
        except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
            valid, detail, location = (
                False,
                type(exc).__name__ + ": " + str(exc)[:190],
                None,
            )
        fingerprint = json.dumps(
            [row, functions, answers[row["id"]]], sort_keys=True
        ).encode()
        cases.append(
            dict(
                id=row["id"],
                input_sha256=hashlib.sha256(fingerprint).hexdigest(),
                passed=valid,
                reason=detail,
                seconds=round(time.monotonic() - started, 3),
                requests=len(client.requests),
                **({"failed_turn": location} if location else {}),
            )
        )
        report = dict(
            upstream=REVISION,
            category="multi_turn_base",
            reasoning=args.effort,
            expected_cases=len(CASE_IDS),
            passed=sum(x["passed"] for x in cases),
            cases=cases,
        )
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)
        print(row["id"], valid, detail, flush=True)


if __name__ == "__main__":
    main()
