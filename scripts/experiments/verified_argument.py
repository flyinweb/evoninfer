"""Propose an unambiguous scalar for Qwen's target-verified tool-call block."""

import re

from evoninfer.engine.proposals import request_proposal as original_proposal

QUOTED = re.compile(r"""`([^`\n]{1,150})`|"([^"\n]{1,150})" """, re.X)
VALUE = re.compile(r"[A-Za-z0-9_./:@+%~-]{1,150}")
IDENTIFIER = re.compile(
    r"(?<![\w./:-])[A-Za-z][\w]*(?:[-_:][A-Za-z0-9_]+)+(?![\w/:-])",
    re.ASCII,
)


def proposal(plan):
    """Extend a single string field only when the user supplied one literal."""
    prefix = original_proposal(plan)
    last = plan["reordered_messages"][-1]
    if last["role"] != "user" or not prefix:
        return prefix
    schema = plan["tools"][0]["function"].get("parameters", {})
    fields = schema.get("properties", {})
    required = schema.get("required")
    if not isinstance(required, list) or len(required) != 1:
        return prefix
    field = required[0]
    if (
        not isinstance(field, str)
        or not isinstance(fields, dict)
        or len(fields) != 1
        or not isinstance(fields.get(field), dict)
        or fields[field].get("type") != "string"
        or not prefix.endswith(f"<parameter={field}>\n")
    ):
        return prefix
    text = last.get("content")
    if not isinstance(text, str) or len(text) > 4096:
        return prefix
    values = {a or b for a, b in QUOTED.findall(text)}
    values.update(
        m.group()
        for m in IDENTIFIER.finditer(text)
        if any(c.isdigit() for c in m.group())
    )
    if len(values) != 1:
        return prefix
    value = values.pop()
    if not VALUE.fullmatch(value):
        return prefix
    return f"{prefix}{value}\n</parameter>\n</function>\n</tool_call>"


def install():
    """Install the experimental policy only in this isolated server process."""
    from evoninfer.engine import backend

    incumbent_prepare = backend.LocalBackend.prepare

    def prepare(self, payload):
        plan = incumbent_prepare(self, payload)
        options = plan["decode_options"]
        if (
            not payload.get("nanoattention_options")
            and plan["reordered_messages"][-1]["role"] == "user"
            and len(options.get("hint_ids", ())) > 16
            and options.get("hint_width") == 16
        ):
            plan["decode_options"] = dict(options, hint_width=32)
        return plan

    backend.request_proposal = proposal
    backend.LocalBackend.prepare = prepare
