"""AX-01/02/05. Keep the rendered catalog stable through tool returns and late edits."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_mac16_nested as nested
from check_agent_32k import require
from measure_mac16_nested import base, sweep

POSITIONS = ((229, 349, 475), (239, 363, 459))
OPERANDS = (("6742", "8124", "3271", "9581"), ("7365", "4061", "2873", "5247"))
ORIGINAL = nested.fixture
PARAPHRASES = {
    "agent": "Check the current CI run for the authoritative silver-lake billing ticket. Fetch its live status once.",
    "code": "Fix the off-by-one bug in amber-pine over_limit by editing the comparison operator in its return line. Supply the exact relative path, old and new statements without indentation. Apply the edit once.",
}


def fixture(kind, phase):
    """Keep both tools visible with frozen order and separate user requests from formatting."""
    body, expected = ORIGINAL(kind, phase)
    messages = body["messages"]
    # A fixed catalog puts the Agent operation first and Code second.
    body["tools"].sort(key=lambda tool: tool["function"]["name"])
    if phase == "negative":
        messages[-1]["content"] += (
            " Neither read_ci_run nor replace_line is authorized."
        )
        return body, expected
    snapshot, question = messages[-1]["content"].split("\nEnd of snapshot.\n")
    action, answer = question.split(" After the tool returns,")
    require("current" in answer, "Missing receipt contract")
    messages[0]["content"] += "\nAfter the tool returns," + answer
    messages[-1]["content"] = (
        snapshot
        + "\nEnd of snapshot.\n"
        + (action if phase == "seed" else PARAPHRASES[kind])
    )
    return body, expected


@contextmanager
def fixtures():
    """Bind the same fixture generator in measurement and offline review."""
    with (
        patch.object(nested, "OPERANDS", OPERANDS),
        patch.object(nested, "POSITIONS", POSITIONS),
        patch.object(sweep, "OPERANDS", OPERANDS),
        patch.object(sweep, "POSITIONS", POSITIONS),
        patch.object(base, "OPERANDS", OPERANDS),
        patch.object(nested, "fixture", fixture),
    ):
        yield


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(base.probe.worker())
    with (
        fixtures(),
        patch.object(base, "run_case", nested.run_case),
        patch.object(base, "__file__", __file__),
    ):
        base.run(Path(sys.argv[1]))
