"""Opt-in host checks for one scoped read. No tool is executed here."""

import json
import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum

from evoninfer import structured

_RESOURCE = re.compile(r"[A-Z]{2,8}-[0-9]{1,12}")
# Use an explicit delimiter set. Never take a substring of a path, a longer
# identifier, a decimal, or text with an invisible boundary.
_DELIMITERS = re.compile(
    r"""[ \t\n\r,;!?()\[\]'"“”‘’、，。！？；：（）【】]+"""
)
_RESULT = re.compile(r"[a-z][a-z0-9_]{0,54}")


class Denial(StrEnum):
    """Host facts for diagnostics, separate from any generated answer."""

    DISABLED = "tools_disabled"
    UNSUPPORTED = "unsupported_result"
    MISSING = "missing_resource"
    INVALID = "invalid_resource"
    AMBIGUOUS = "ambiguous_resource"
    OUTSIDE_SCOPE = "outside_scope"


@dataclass(frozen=True)
class ReadGrant:
    """One host-approved read in one principal, workspace and policy revision.

    The owner must supply the current grant independently of model and API
    input. Mint a new scope on any identity, task or permission change.
    """

    scope: str = field(repr=False)
    result: str
    resource_id: str = field(repr=False)

    def __post_init__(self):
        if (
            not isinstance(self.scope, str)
            or not 1 <= len(self.scope) <= 256
            or not self.scope.isprintable()
            or not self.scope.strip()
            or not isinstance(self.result, str)
            or not _RESULT.fullmatch(self.result)
            or self.result == "other"
            or not isinstance(self.resource_id, str)
            or not _RESOURCE.fullmatch(self.resource_id)
        ):
            raise ValueError("Invalid read grant")


def _reference(text):
    """Recognize one standalone literal. Never normalize a value into a match."""
    if not isinstance(text, str) or len(text) > 131072:
        return Denial.INVALID
    found = None
    for token in _DELIMITERS.split(text):
        if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in token):
            return Denial.INVALID
        # A single period may end the sentence, but cannot split a token.
        value = token.removesuffix(".")
        if _RESOURCE.fullmatch(value):
            if found is not None:
                return Denial.AMBIGUOUS
            found = value
        elif any(c.isnumeric() for c in token) and any(
            unicodedata.category(c) == "Pd" or c == "−" for c in token
        ):
            # A second malformed reference must not disappear beside a valid one.
            return Denial.INVALID
    return found if found is not None else Denial.MISSING


def _selection(result):
    return {
        "type": "object",
        "properties": {"result": result},
        "required": ["result"],
        "additionalProperties": False,
    }


def selection_format(results: tuple[str, ...]) -> dict:
    """Compile a closed result vocabulary independent of installed reads."""
    if (
        not isinstance(results, tuple)
        or not 1 <= len(results) <= 127
        or any(
            not isinstance(key, str) or not _RESULT.fullmatch(key)
            for key in results
        )
        or "other" in results
        or len(set(results)) != len(results)
    ):
        raise ValueError("Invalid result vocabulary")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "requested_result",
            "strict": True,
            "schema": _selection(
                {"type": "string", "enum": [*results, "other"]}
            ),
        },
    }


def _arguments():
    return {
        "type": "object",
        "properties": {"resource_id": {"type": "string"}},
        "required": ["resource_id"],
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class ReadProposal:
    """A model may propose this read. The owner still controls execution."""

    grant: ReadGrant

    def tool(self):
        """Expose a fresh definition without supplying a target or default."""
        return {
            "type": "function",
            "function": {
                "name": "read_" + self.grant.result,
                "parameters": _arguments(),
            },
        }

    def verify(self, current, message, finish):
        """Reject stale scope and malformed or ungrounded calls without repair."""
        if not isinstance(current, ReadGrant) or current != self.grant:
            raise PermissionError("Read scope expired")
        if (
            finish != "tool_calls"
            or not isinstance(message, dict)
            or message.get("role") != "assistant"
            or message.get("content") not in (None, "")
            or message.get("function_call") is not None
            or message.get("refusal") not in (None, "")
            or not isinstance(calls := message.get("tool_calls"), list)
            or len(calls) != 1
            or not isinstance(call := calls[0], dict)
            or call.keys() != {"id", "type", "function"}
            or call.get("type") != "function"
            or not isinstance(call.get("id"), str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", call["id"])
            or not isinstance(fn := call.get("function"), dict)
            or fn.keys() != {"name", "arguments"}
            or fn["name"] != "read_" + current.result
            or not isinstance(fn["arguments"], str)
            or len(fn["arguments"]) > 1024
        ):
            raise ValueError("Expected one complete registered read")
        raw = fn["arguments"]
        structured.verify({"content": raw}, "stop", _arguments())
        if json.loads(raw)["resource_id"] != current.resource_id:
            raise PermissionError("Proposed resource is outside the read scope")


def prepare_read(
    grant: ReadGrant | None,
    text: str,
    selection: dict,
    finish: str,
    *,
    tool_choice: str,
) -> ReadProposal | Denial:
    """Check a result-only decision before exposing a tool to the model.

    Accept only a completed, buffered selection. The caller retains the raw
    message. A denial exposes no tool. Protocol errors must stop the turn.
    """
    if tool_choice != "auto" or grant is None:
        return Denial.DISABLED
    if not isinstance(grant, ReadGrant):
        raise TypeError("Expected a host read grant")
    if (
        finish != "stop"
        or not isinstance(selection, dict)
        or selection.get("role") != "assistant"
        or not isinstance(selection.get("content"), str)
        or len(selection["content"]) > 1024
    ):
        raise ValueError("Incomplete read selection")
    structured.verify(
        selection,
        finish,
        _selection({"type": "string"}),
    )
    if json.loads(selection["content"])["result"] != grant.result:
        return Denial.UNSUPPORTED
    reference = _reference(text)
    if isinstance(reference, Denial):
        return reference
    if reference != grant.resource_id:
        return Denial.OUTSIDE_SCOPE
    return ReadProposal(grant)
