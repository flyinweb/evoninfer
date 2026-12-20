"""AX-02. Freeze a separate 1K continuation with a new, short operation."""

import json

from agent_32k_cases import archive, sha
from check_agent_32k import require
from mac16_delta_cases import unique
from screen_splash import merge_calls

LENGTHS = {"agent": 2186, "code": 2170}


def update(kind, length):
    """Use the same archive start as the long output test with a fresh task."""
    if kind == "agent":
        change = (
            "Release cedar-sky now has authoritative billing ticket CI-75391. "
            "CI-75319 is the retired candidate. Look up the authoritative ticket for "
            "cedar-sky using read_ci_run once."
        )
    elif kind == "code":
        change = (
            "The current file services/billing/refund.py contains this line:\n"
            "    return amount < 4297\n"
            "Include the boundary value. Call replace_line exactly once with "
            "the relative path and both lines without indentation. Change only the comparison operator."
        )
    else:
        raise ValueError("Unknown job")
    return (
        "The following project repository excerpt is background only.\n"
        + archive()[75000 : 75000 + length]
        + "\nEnd background. New task. "
        + change
        + " Return only the tool call."
    )


def action(row):
    """Reject incomplete, extra or ambiguous proposals before dry execution."""
    require(
        row["done"] is True
        and row["finish"] == "tool_calls"
        and row["text"] == "",
        "Expected only one complete action",
    )
    (call,) = merge_calls(row["parts"])
    require(call["type"] == "function" and call["id"], "Invalid action frame")
    fn = call["function"]
    args = json.loads(fn["arguments"], object_pairs_hook=unique)
    return call, fn["name"], args


def execute(kind, name, args):
    """Bind an independent fixture receipt to an exact lookup or in-memory diff."""
    if kind == "agent":
        require(
            name == "read_ci_run" and args == {"ticket": "CI-75391"},
            "Wrong updated CI ticket",
        )
        return {"status": "passed", "receipt": sha(args["ticket"])[:12]}
    require(
        kind == "code"
        and name == "replace_line"
        and args
        == dict(
            path="services/billing/refund.py",
            old="return amount < 4297",
            new="return amount <= 4297",
        ),
        "Wrong updated edit",
    )
    source = "def refund(amount):\n    return amount < 4297\n"
    result = source.replace(args["old"], args["new"])
    require(
        result == "def refund(amount):\n    return amount <= 4297\n",
        "Unexpected diff",
    )
    return {"status": "fixed", "receipt": sha(result)[:12]}
