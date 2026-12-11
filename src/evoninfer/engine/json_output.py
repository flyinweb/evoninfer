"""Honor an explicit request for bare JSON while preserving generated values."""

import json
import re

from evoninfer.vendor.codegraff_adapter import AdapterError

BARE_JSON = re.compile(
    r"\b(?:reply|respond|return|output|emit|give|provide|answer)\s+(?:with\s+)?(?:only\s+(?:with\s+)?|just\s+|bare\s+|raw\s+|plain\s+)(?:a\s+|an\s+)?(?:valid\s+)?json\b|\bjson\s+only\b",
    re.I,
)
MARKDOWN = re.compile(r"\b(?:markdown|code fence|backticks?)\b", re.I)
FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.+?)\r?\n[ \t]*```", re.I | re.S)


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON numeric constant {value}")


def requested(payload):
    """Recognize an explicit JSON contract in the latest user instruction."""
    if payload.get("response_format") == {"type": "json_object"}:
        return True
    text = next(
        (
            m.get("content")
            for m in reversed(payload.get("messages", []))
            if m.get("role") == "user"
        ),
        "",
    )
    return (
        isinstance(text, str)
        and bool(BARE_JSON.search(text))
        and not MARKDOWN.search(text)
    )


def is_document(text):
    """Validate syntax without using task data or interpreting answer fields."""
    try:
        json.loads(text, parse_constant=_invalid_constant)
    except (ValueError, RecursionError, TypeError):
        return False
    return True


def greedy_tool_document(payload):
    """Identify greedy, reasoning-off tool calls with an explicit JSON contract."""
    return (
        bool(payload.get("tools"))
        and payload.get("temperature") == 0
        and payload.get("reasoning_effort") == "off"
        and requested(payload)
    )


def repeat_observation(messages, proposed):
    """Identify an exact repeated tool call immediately after its observation."""
    if not messages or messages[-1].get("role") != "tool" or len(proposed) != 1:
        return False
    observation = messages[-1].get("tool_call_id")
    older = next(
        (m for m in reversed(messages[:-1]) if m.get("role") == "assistant"), {}
    )
    previous = next(
        (c for c in older.get("tool_calls", []) if c.get("id") == observation),
        None,
    )
    return previous is not None and previous.get("function") == proposed[0].get(
        "function"
    )


def content(payload, message, *, stopped):
    """Remove a single outer fence only when the caller requires JSON output."""
    original = message.get("content") or ""
    if not stopped or message.get("tool_calls"):
        return original
    strict = payload.get("response_format") == {"type": "json_object"}
    if not strict:
        if not original.lstrip().startswith("```"):
            return original
        if not requested(payload):
            return original
    fenced = FENCE.fullmatch(original.strip())
    candidate = fenced[1].strip() if fenced else original
    try:
        value = json.loads(candidate, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        if strict:
            raise AdapterError(
                "Generation did not produce a valid JSON object", 502
            ) from exc
        return original
    if strict and not isinstance(value, dict):
        raise AdapterError("Generation did not produce a JSON object", 502)
    return candidate if fenced else original
