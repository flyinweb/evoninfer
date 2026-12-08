"""Honor an explicit request for bare JSON while preserving generated values."""

import json
import re

from nanoagent.vendor.codegraff_adapter import AdapterError

BARE_JSON = re.compile(
    r"\b(?:reply|respond|return|output|emit|give|provide|answer)\s+(?:with\s+)?(?:only\s+(?:with\s+)?|just\s+|bare\s+|raw\s+|plain\s+)(?:a\s+|an\s+)?(?:valid\s+)?json\b|\bjson\s+only\b",
    re.I,
)
MARKDOWN = re.compile(r"\b(?:markdown|code fence|backticks?)\b", re.I)
FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.+?)\r?\n[ \t]*```", re.I | re.S)


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON numeric constant {value}")


def content(payload, message, *, stopped):
    """Remove a single outer fence only when the caller requires JSON output."""
    original = message.get("content") or ""
    if not stopped or message.get("tool_calls"):
        return original
    strict = payload.get("response_format") == {"type": "json_object"}
    if not strict:
        if not original.lstrip().startswith("```"):
            return original
        instruction = next(
            (
                m.get("content")
                for m in reversed(payload.get("messages", []))
                if m.get("role") == "user"
            ),
            "",
        )
        if (
            not isinstance(instruction, str)
            or not BARE_JSON.search(instruction)
            or MARKDOWN.search(instruction)
        ):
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
