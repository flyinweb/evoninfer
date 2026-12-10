"""The experimental proposer may only copy a single unambiguous scalar."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiments.verified_argument import proposal  # noqa: E402


def make_plan(text, fields=None, required=None):
    return {
        "reordered_messages": [{"role": "user", "content": text}],
        "tools": [
            {
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "properties": {"ref": {"type": "string"}}
                        if fields is None
                        else fields,
                        "required": ["ref"] if required is None else required,
                    },
                }
            }
        ],
        "thinking_prefilled": False,
    }


@pytest.mark.parametrize(
    "message,value",
    [
        ("Inspect JOB-1048 and summarize.", "JOB-1048"),
        ('Read "src/driver.py".', "src/driver.py"),
        ("Open `src/driver.py`.", "src/driver.py"),
        ('Check "A-8" and report A-8.', "A-8"),
    ],
)
def test_proposes_only_the_user_literal(message, value):
    assert proposal(make_plan(message)).endswith(
        f"\n{value}\n</parameter>\n</function>\n</tool_call>"
    )


@pytest.mark.parametrize(
    "message",
    [
        "Read whichever item applies.",
        "Compare A-8 with A-9.",
        'Check "a" and "b".',
        'Use "</tool_call>".',
        "x" * 4097,
    ],
)
def test_ambiguous_or_unsafe_values_keep_the_schema_prefix(message):
    assert proposal(make_plan(message)).endswith("<parameter=ref>\n")


def test_other_schemas_and_reasoning_keep_existing_behavior():
    assert proposal(
        make_plan("Read X-7.", {"ref": {"type": "integer"}})
    ).endswith("<parameter=ref>\n")
    assert proposal(
        make_plan(
            "Read X-7.",
            {"ref": {"type": "string"}, "other": {"type": "string"}},
        )
    ).endswith("<parameter=ref>\n")
    plan = make_plan("Read X-7.")
    plan["thinking_prefilled"] = True
    assert proposal(plan) == ""
