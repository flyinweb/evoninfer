"""AX-01/05. Separate an autonomous operation decision from typed arguments."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac16_catalog as catalog
from agent_32k_cases import fingerprint
from check_agent_32k import require
from measure_mac16_catalog import base, nested

from evoninfer import structured

POSITIONS = ((211, 334, 481), (253, 361, 457))
OPERANDS = (("6859", "7412", "9467", "3917"), ("5368", "3896", "6723", "8193"))
OPERATIONS = {"agent": "read_ci_run", "code": "replace_line"}
FIELDS = {"read_ci_run": ("ticket",), "replace_line": ("path", "old", "new")}


def fixtures():
    """Keep the original task grader and use unseen values and positions."""
    return patch.multiple(catalog, POSITIONS=POSITIONS, OPERANDS=OPERANDS)


def fixture(kind, phase):
    """Every first decision starts cold. Both positive operations occur in each position."""
    body, expected = catalog.fixture(kind, phase)
    if phase == "repeat" or (phase == "negative" and kind == "code"):
        body["tools"].reverse()
    body["prompt_cache_key"] = f"split-v1-{kind}-{phase}"
    return body, expected


def constrained(body, instruction, name, schema):
    """Keep definitions visible. No operation is executable during a typed stage."""
    *history, question = body["messages"]
    messages = [
        *history,
        dict(question, content=question["content"] + "\n\n" + instruction),
    ]
    return dict(
        body,
        messages=messages,
        tool_choice="none",
        response_format=dict(
            type="json_schema",
            json_schema=dict(name=name, strict=True, schema=schema),
        ),
    )


def select(body):
    """Compile the declared operation names plus an explicit abstention."""
    names = [item["function"]["name"] for item in body["tools"]]
    require(
        len(names) == 2 and set(names) == set(FIELDS), "Unsupported catalog"
    )
    return constrained(
        body,
        "Plan only. Which one operation does the request authorize and require? "
        "Return its name in operation, or none when no operation is needed or allowed. "
        "Do not generate arguments yet.",
        "selection",
        nested.closed(operation=dict(type="string", enum=[*names, "none"])),
    )


def arguments(body, name):
    """Generate types only. The unchanged local grader enforces exact line contents."""
    return constrained(
        body,
        f"Selected operation: {name}. Return just its arguments as a JSON object. "
        "Use the exact values supported by the repository snapshot and the request.",
        "arguments",
        nested.closed(**{key: dict(type="string") for key in FIELDS[name]}),
    )


def start(body, expected, split):
    """Keep direct auto-selection unchanged in the comparison arm."""
    if split:
        return "select", select(body)
    return ("abstain" if expected else "action"), body


def advance(kind, phase, original, expected, request, call):
    """Stop at the first failure. Never substitute the grader's choice or values."""
    step = call["step"]
    if step in ("select", "arguments", "answer"):
        if call["finish"] == "length":
            return None, None, "truncated"
        if base.lines.attempted(call):
            return None, None, "unwanted_call"
        try:
            structured.verify(
                dict(content=call["text"]),
                call["finish"],
                structured.schema(request),
            )
        except ValueError:
            return None, None, "invalid_" + step
        result = json.loads(call["text"])
        if step == "select":
            choice = result["operation"]
            if choice == "none":
                if not expected:
                    return None, None, "missing_action"
                return (
                    "answer",
                    constrained(
                        original,
                        "Provide the requested answer in the string field answer.",
                        "read_only",
                        nested.closed(answer=dict(type="string")),
                    ),
                    None,
                )
            if expected:
                return None, None, "unwanted_selection"
            if choice != OPERATIONS[kind]:
                return None, None, "wrong_tool"
            return "arguments", arguments(original, choice), None
        if step == "answer":
            return (
                None,
                None,
                "pass" if result["answer"] == expected else "wrong_negative",
            )
        # Simulate the OpenAI call envelope only for the in-memory fixture.
        # Its name comes from the previous selection and the argument bytes
        # are exactly the model's JSON. Keep both native outputs in the ledger.
        action = dict(
            type="function",
            id="call_local",
            function=dict(name=call["selected"], arguments=call["text"]),
        )
        call = dict(
            step="action", text="", finish="tool_calls", raw_calls=[action]
        )
        request = original
    following, verdict = nested.advance(
        kind, phase, request, call, True, expected
    )
    if verdict:
        return None, None, verdict
    following["prompt_cache_key"] = original["prompt_cache_key"]
    return (
        ("receipt" if call["step"] == "action" else "recall"),
        following,
        None,
    )


def run_case(client, row, split, persist):
    """Use the shared private reader and preserve every native proposal."""
    kind, phase = row["kind"], row["phase"]
    body, expected = fixture(kind, phase)
    row.update(split=split, original=fingerprint(body))
    step, request = start(body, expected, split)
    while step:
        call = dict(step=step)
        if step == "arguments":
            call["selected"] = json.loads(row["calls"][0]["text"])["operation"]
        row["calls"].append(call)
        nested.ask(client, request, call)
        persist()
        step, request, verdict = advance(
            kind, phase, body, expected, request, call
        )
    row.update(verdict=verdict, passed=verdict == "pass")


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(base.probe.worker())
    with (
        fixtures(),
        catalog.fixtures(),
        patch.object(base, "run_case", run_case),
        patch.object(base, "__file__", __file__),
    ):
        base.run(Path(sys.argv[1]))
