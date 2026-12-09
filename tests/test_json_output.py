"""Verify that JSON delivery never repairs or invents model values."""

import pytest

from evoninfer.engine.json_output import content
from evoninfer.vendor.codegraff_adapter import AdapterError


@pytest.mark.parametrize(
    ("instruction", "text", "expected"),
    [
        (
            "Return only JSON.",
            '```json\n{"city":"Lima"}\n```',
            '{"city":"Lima"}',
        ),
        (
            "Reply only with JSON containing the list.",
            "```\n[2, 1]\n```",
            "[2, 1]",
        ),
        (
            "Give a Markdown block. Return only JSON inside.",
            "```json\n{}\n```",
            "```json\n{}\n```",
        ),
        ("Explain JSON.", "```json\n{}\n```", "```json\n{}\n```"),
        (
            "Return only JSON.",
            "Here it is: ```json\n{}\n```",
            "Here it is: ```json\n{}\n```",
        ),
        ("Return only JSON.", "```json\n{bad}\n```", "```json\n{bad}\n```"),
    ],
)
def test_requested_representation(instruction, text, expected):
    request = {
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "tool", "content": "opaque observation"},
        ]
    }
    assert content(request, {"content": text}, stopped=True) == expected
    assert content(request, {"content": text}, stopped=False) == text
    assert (
        content(request, {"content": text, "tool_calls": [{}]}, stopped=True)
        == text
    )


def test_json_object_mode():
    request = {"response_format": {"type": "json_object"}}
    assert (
        content(request, {"content": '```json\n{"x": 0}\n```'}, stopped=True)
        == '{"x": 0}'
    )
    for value in ("[]", "NaN", "text"):
        with pytest.raises(AdapterError):
            content(request, {"content": value}, stopped=True)
