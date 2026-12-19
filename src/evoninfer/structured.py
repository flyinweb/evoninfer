"""Bounded strict output contracts shared by the API and both local providers."""

import json
import math
import re

from evoninfer.http import RequestError

TYPES = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def _require(condition, reason):
    if not condition:
        raise RequestError(reason, 400, "invalid_json_schema")


def _node(node, depth):
    _require(
        isinstance(node, dict) and depth <= 8, "Invalid or deeply nested schema"
    )
    kind = node.get("type")
    _require(isinstance(kind, str) and kind in TYPES, "Unsupported schema type")
    allowed = {"type", "description"}
    _require(
        isinstance(node.get("description", ""), str), "Invalid description"
    )
    size = 1
    if kind == "object":
        allowed.update(("properties", "required", "additionalProperties"))
        fields, required = node.get("properties"), node.get("required")
        _require(
            isinstance(fields, dict)
            and node.get("additionalProperties") is False
            and isinstance(required, list)
            and all(isinstance(key, str) for key in required)
            and len(required) == len(fields)
            and set(required) == fields.keys(),
            "Require every property exactly once and set additionalProperties to false",
        )
        size += sum(_node(item, depth + 1) for item in fields.values())
    elif kind == "array":
        allowed.add("items")
        size += _node(node.get("items"), depth + 1)
    elif kind == "string" and "enum" in node:
        allowed.add("enum")
        values = node["enum"]
        _require(
            isinstance(values, list)
            and 1 <= len(values) <= 128
            and all(isinstance(v, str) for v in values)
            and len(set(values)) == len(values),
            "Expected a nonempty enum of distinct strings",
        )
    _require(not node.keys() - allowed, "Unsupported JSON Schema keyword")
    return size


def schema(payload):
    """Validate before admission. Never forward arbitrary grammar or references."""
    fmt = payload.get("response_format")
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        return None
    spec = fmt.get("json_schema")
    _require(
        fmt.keys() == {"type", "json_schema"}
        and isinstance(spec, dict)
        and not spec.keys() - {"name", "description", "strict", "schema"}
        and spec.get("strict") is True
        and isinstance(spec.get("name"), str)
        and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", spec["name"])
        and isinstance(spec.get("description", ""), str),
        "Expected a named json_schema with strict set to true",
    )
    try:
        encoded = json.dumps(spec, allow_nan=False)
    except (ValueError, RecursionError, TypeError) as exc:
        raise RequestError(
            "Invalid schema encoding", 400, "invalid_json_schema"
        ) from exc
    _require(
        len(encoded) <= 32768 and "<|" not in encoded,
        "Unsafe or oversized schema",
    )
    root = spec.get("schema")
    _require(
        _node(root, 1) <= 128 and root["type"] == "object",
        "Expected a bounded object schema",
    )
    if payload.get("tools") and payload.get("tool_choice", "auto") != "none":
        raise RequestError(
            "Use tool_choice=none for the structured answer after tool selection.",
            400,
            "unsupported_tool_choice",
        )
    return root


def adapter_payload(payload):
    """The text adapter validates messages and tool definitions independently."""
    if schema(payload) is None:
        return payload
    return {k: v for k, v in payload.items() if k != "response_format"}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite number")
    return number


def _matches(value, node):
    if type(value) not in TYPES[node["type"]]:
        return False
    if isinstance(value, dict):
        props = node["properties"]
        return value.keys() == props.keys() and all(
            _matches(value[key], sub) for key, sub in props.items()
        )
    if isinstance(value, list):
        return all(_matches(v, node["items"]) for v in value)
    return "enum" not in node or value in node["enum"]


def _text_only(message):
    # A reader may send its refusal separately from otherwise valid JSON.
    if isinstance(message, dict) and message.get("refusal") is not None:
        if not isinstance(message["refusal"], str):
            return False
        if message["refusal"]:
            raise RequestError(
                "The model declined the structured answer.",
                502,
                "structured_output_refused",
            )
    return (
        isinstance(message, dict)
        and message.get("tool_calls") in (None, [])
        and message.get("function_call") is None
        and all(
            message.get(k) is None or isinstance(message[k], str)
            for k in ("content", "reasoning_content")
        )
    )


def _single(choices):
    return (
        isinstance(choices, list)
        and len(choices) == 1
        and isinstance(choices[0], dict)
        and type(choices[0].get("index", 0)) is int
        and choices[0].get("index", 0) == 0
    )


def verify_chunk(choices, finished):
    """Allow usage-only frames after a single answer, never new choices."""
    if choices == []:
        return
    if (
        finished is not None
        or not _single(choices)
        or not _text_only(choices[0].get("delta", {}))
    ):
        raise RequestError(
            "Unexpected structured output stream.",
            502,
            "structured_output_invalid",
        )


def verify(message, finish, root):
    """Reject mismatches without repairing text or fabricating a complete result."""
    if not _text_only(message):
        raise RequestError(
            "Expected a text-only structured answer.",
            502,
            "structured_output_invalid",
        )
    try:
        text = message.get("content")
        if finish == "length":
            return
        if finish != "stop" or not isinstance(text, str):
            raise ValueError("Unexpected completion")
        value = json.loads(
            text,
            object_pairs_hook=_unique,
            parse_float=_finite,
            parse_constant=_finite,
        )
        if not isinstance(value, dict) or (
            root is not None and not _matches(value, root)
        ):
            raise ValueError("Wrong shape")
    except (ValueError, RecursionError) as exc:
        raise RequestError(
            "Generated answer violated the requested JSON contract.",
            502,
            "structured_output_invalid",
        ) from exc


def verify_result(result, root):
    """Enforce the contract even for providers that lack constrained decoding."""
    choices = result.get("choices") if isinstance(result, dict) else None
    if not _single(choices):
        raise RequestError(
            "Expected one structured answer.", 502, "structured_output_invalid"
        )
    choice = choices[0]
    verify(choice.get("message"), choice.get("finish_reason"), root)
