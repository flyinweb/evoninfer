"""Regrade declared JSON contracts without counting retries or leaking answers."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mac16_receipts as check

    return check


def test_schema_does_not_contain_the_grade(gate):
    study = gate.study
    assert study.SCHEMA["properties"] == {
        key: {"type": "string"} for key in ("status", "receipt")
    }
    for kind in ("agent", "code"):
        messages, tools = study.sweep.fixture(kind, 0, "seed")
        base = study.request(kind, messages, tools, "seed", False)
        assert study.request(kind, messages, tools, "seed", True) == base
        messages.append(dict(role="tool", content="{}"))
        receipt = study.request(kind, messages, tools, "seed", True)
        assert receipt["tools"] == tools and receipt["tool_choice"] == "none"
        assert receipt["response_format"] == study.FORMAT
        messages.append(dict(role="user", content="Repeat the receipt."))
        assert "response_format" not in study.request(
            kind, messages, tools, "seed", True
        )


def test_receipt_values_and_raw_negatives(gate):
    path = gate.STUDY / "attempts/20261219T094950Z-27fc33ad"
    report = gate.audit(path)
    assert report["retain"]
    for kind in ("agent", "code"):
        result = report["results"]["strict"][kind]
        assert result["negative"] == dict(
            passed=True, attempted=False, truncated=False
        )
        assert all(
            j["first_correct"]
            and j["receipt_correct"]
            and j["passed"]
            and j["receipt_cached"] >= 27000
            for j in result["jobs"]
        )
    control = report["results"]["control"]["agent"]
    assert control["jobs"][1]["fenced_receipt"]
    assert control["continuous"]["tok_s"] is None
    assert report["results"]["strict"]["agent"]["continuous"]["tok_s"] is None
    study = gate.study
    with (
        patch.object(study.sweep, "OPERANDS", study.OPERANDS),
        patch.object(study.sweep, "POSITIONS", study.POSITIONS),
    ):
        arm = gate.load(path / "cases.json")["arms"][1]
        action = arm["cases"][0]["calls"][1]
        original = action["text"]
        action["text"] = json.dumps(
            dict(json.loads(original), receipt="plausible but wrong")
        )
        with pytest.raises(ValueError, match="Continuation after failure"):
            gate.grade_arm(arm, True)
        action["text"] = original
        arm["cases"][2]["calls"][0]["text"] = "<tool_call>"
        with pytest.raises(ValueError, match="Negative control drift"):
            gate.grade_arm(arm, True)
