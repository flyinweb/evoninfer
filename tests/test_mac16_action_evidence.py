"""Keep offline vetoes separate from real model and reader failures."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/mac16-action-evidence"


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import analyze_mac16_actions

    return analyze_mac16_actions


def test_replay_counts_are_distinct(check):
    (file,) = STUDY.glob("attempts/*/cases.json")
    report = json.loads(file.read_text())
    assert len({r["id"] for r in report["cases"]}) == 230
    assert len(report["reader_blocked_negative"]) == 1
    assert report["reader_blocked_positive"] == {}
    raw = report["raw_negative"]
    assert len(raw["unwanted"]) == len(raw["truncated"]) == 5
    assert len(set(raw["unwanted"]) & set(raw["truncated"])) == 1
    for i, name in enumerate(check.CHECKS):
        screen = check.evaluate(report["cases"], i)
        assert screen == report["checks"][name]
        assert (
            len(screen["caught_visible"]) + len(screen["missed_visible"]) == 4
        )
        assert (
            screen["retained_correct"] + len(screen["rejected_correct"]) == 187
        )
        assert not screen["screen_pass"]
    assert report["score"]["correct"] == 187
    assert sum(report["wrong_fields"].values()) == 12


@pytest.mark.parametrize(
    ("value", "text", "present"),
    [
        (5, "10.5 million", False),
        (5, "-5", False),
        (5, "50 units", False),
        (5, "Get 5.", True),
        ("new york", "New   York", True),
        ("en", "English", False),
        (False, "false", True),
        ("", "empty", False),
    ],
)
def test_literal_boundaries(check, value, text, present):
    assert check.literal(value, text) is present


def test_nested_required_fields_and_optional_type(check):
    value = {"items": [{"name": "current", "units": True}], "limit": 2}
    obj = dict(
        type="object",
        required=["name", "units"],
        properties=dict(name=dict(type="string"), units=dict(type="integer")),
    )
    node = dict(
        type="object",
        required=["items"],
        properties=dict(
            items=dict(type="array", items=obj),
            limit=dict(type="number", maximum=1),
        ),
    )
    assert list(check.inspect(value, node, "prior")) == [
        ("strings", "$.items[0].name", "no-literal"),
        ("shape", "$.items[0].units", "type"),
        ("shape", "$.limit", "maximum"),
    ]


def test_closed_names_are_stricter_than_dynamic_dictionaries(check):
    assert list(check.inspect({"math": 98}, {"type": "object"}, "")) == [
        ("shape", "$.math", "unknown")
    ]


def test_duplicate_and_unknown_operation(check):
    spec = dict(name="lookup", parameters=dict(type="object"))
    body = dict(tools=[dict(function=spec)], messages=[dict(content="read it")])
    fn = dict(name="lookup", arguments='{"name":1,"name":2}')
    assert check.screen(body, dict(function=fn)) == [("shape", "$", "json")]
    fn["name"] = "other"
    assert check.screen(body, dict(function=fn)) == [
        ("shape", "$", "operation")
    ]


def test_diagnostics_cannot_change_the_rubric(check):
    row = dict(
        finish="tool_calls",
        tool_calls=[
            dict(
                type="function",
                id="x",
                function=dict(name="evaluate", arguments='{"expr":"3x^2"}'),
            )
        ],
    )
    answer = {"evaluate": {"expr": ["3x**2"]}}
    assert check.field_errors(row["tool_calls"][0], answer) == {
        "expr": "exponent-notation"
    }
    assert check.gate.verdict(row, answer) == "argument-value"
