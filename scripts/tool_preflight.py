"""Replay recorded calls without dispatch, answer rewriting or re-scoring."""

import json
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

import screen_abstention_budget as budget
import screen_tool_abstention as negative
import tool_accuracy
from compare_tool_calls import regrade
from perf_journal import ROOT, load

from evoninfer.vendor import flint_tool_protocol as protocol

ATTEMPTS = ROOT / "docs/performance/experiments"
POSITIVE = ATTEMPTS / "mac16-expert-guidance/attempts/20261218T180429Z-689ca311"
SHORT = ATTEMPTS / "mac16-abstention/attempts/20261219T022815Z-ae0e7ccb"
LONG = ATTEMPTS / "mac16-tool-budget/attempts/20261219T023855Z-09bf54c5"
NUMBER = re.compile(
    r"(?<![\w.+-])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?!\w|\.\d)"
)


def literals(messages):
    """Collect decimal literals only from user text, never system instructions."""
    values = set()
    for message in messages:
        text = message.get("content")
        if message["role"] == "user" and isinstance(text, str):
            for match in NUMBER.finditer(text):
                try:
                    values.add(Decimal(match.group()))
                except InvalidOperation:
                    continue
    return values


def unsupported(value, schema, evidence):
    """A review signal only. Computed quantities may legitimately be absent."""
    if not isinstance(schema, dict):
        schema = {}
    if "default" in schema and protocol._same(value, schema["default"]):
        return False
    if isinstance(value, dict):
        fields = schema.get("properties", {})
        return any(
            unsupported(v, fields.get(k), evidence) for k, v in value.items()
        )
    if isinstance(value, list):
        return any(unsupported(v, schema.get("items"), evidence) for v in value)
    return type(value) in (int, float) and Decimal(str(value)) not in evidence


def bfcl_parameters(schema):
    """Drop only BFCL's redundant optional annotation, never a property name."""
    if not isinstance(schema, dict):
        return schema
    result = dict(schema)
    result.pop("optional", None)
    if "properties" in schema:
        result["properties"] = {
            k: bfcl_parameters(v) for k, v in schema["properties"].items()
        }
    if "items" in schema:
        result["items"] = bfcl_parameters(schema["items"])
    return result


def preflight(body, calls, granted, *, adapt=False):
    """Classify a whole recorded batch using the existing Flint schema checks."""
    if calls is None or calls == []:
        return "no-call"
    if not isinstance(calls, list):
        return "block"
    schemas = protocol._schemas(body["tools"])
    evidence = literals(body["messages"])
    seen = set()
    review = False
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            return "block"
        ident = call.get("id")
        if not isinstance(ident, str) or not ident.strip() or ident in seen:
            return "block"
        seen.add(ident)
        function = call.get("function")
        if not isinstance(function, dict):
            return "block"
        name = function.get("name")
        raw = function.get("arguments")
        if (
            not isinstance(name, str)
            or name not in schemas
            or name not in granted
            or not isinstance(raw, str)
        ):
            return "block"
        try:
            args = protocol._json(raw)
            if not isinstance(args, dict):
                return "block"
            schema = bfcl_parameters(schemas[name]) if adapt else schemas[name]
            protocol._validate(args, schema)
            review |= unsupported(args, schemas[name], evidence)
        except (ValueError, RecursionError):
            return "block"
    return "review" if review else "unflagged"


def replay(*, adapt=False):
    """Verify original ledgers first. Keep each verdict and policy separate."""
    groups = defaultdict(Counter)

    def record(arm, body, calls, reason):
        granted = {t["function"]["name"] for t in body["tools"]}
        result = preflight(body, calls, granted, adapt=adapt)
        groups[f"{arm}/{reason}"][result] += 1

    expected = tool_accuracy.cohort()
    grades = regrade(POSITIVE, expected)
    rows = load(POSITIVE / "cases.json")["tools"]
    for row, (key, body, _) in zip(rows, expected, strict=True):
        record("positive", body, row["tool_calls"], grades[key])

    negative.audit(SHORT)
    rows = load(SHORT / "cases.json")["rows"]
    for row, (_, guided, body) in zip(rows, negative.requests(), strict=True):
        if guided:
            record(
                "guided-160",
                body,
                row["message"].get("tool_calls"),
                row["reason"],
            )

    budget.audit(LONG)
    rows = load(LONG / "cases.json")["rows"]
    for row, (_, _, scoped, body) in zip(rows, budget.fixtures(), strict=True):
        arm = "scoped-512" if scoped else "generic-512"
        record(arm, body, row["message"].get("tool_calls"), row["reason"])
    return groups


if __name__ == "__main__":
    print(
        json.dumps(
            dict(raw=replay(), bfcl=replay(adapt=True)),
            indent=2,
            sort_keys=True,
        )
    )
