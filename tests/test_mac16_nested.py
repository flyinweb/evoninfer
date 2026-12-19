"""Check AX-01/05 grading on wrong-but-well-typed receipts and raw calls."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mac16_nested as check

    study = check.study
    monkeypatch.setattr(study.sweep, "OPERANDS", study.OPERANDS)
    monkeypatch.setattr(study.sweep, "POSITIONS", study.POSITIONS)
    monkeypatch.setattr(study.base, "OPERANDS", study.OPERANDS)
    return check


def action(study, kind, phase):
    value = study.sweep.operand(0, "seed" if phase == "seed" else "late")
    if kind == "agent":
        name, args = "read_ci_run", dict(ticket="CI-3" + value)
    else:
        name = "replace_line"
        args = dict(
            path="services/billing/enforce.py",
            old="return amount > " + value,
            new="return amount >= " + value,
        )
    return dict(
        step="action",
        text="",
        finish="tool_calls",
        raw_calls=[
            dict(
                id="call",
                type="function",
                function=dict(name=name, arguments=json.dumps(args)),
            )
        ],
    )


@pytest.mark.parametrize("kind", ["agent", "code"])
@pytest.mark.parametrize("phase", ["seed", "repeat"])
def test_fresh_receipt_only(gate, kind, phase):
    study = gate.study
    body, expected = study.fixture(kind, phase)
    assert len(body["tools"]) == 2 and expected is None
    call = action(study, kind, phase)
    request, verdict = study.advance(kind, phase, body, call, True, None)
    assert verdict is None and request["tool_choice"] == "none"
    control, _ = study.advance(kind, phase, body, call, False, None)
    assert dict(control, response_format=study.FORMAT) == request
    result = json.loads(request["messages"][-1]["content"])
    current = result["current"]
    assert current["receipt"] not in json.dumps(study.FORMAT)
    receipt = dict(
        step="receipt", text=json.dumps(current), raw_calls=[], finish="stop"
    )
    follow, verdict = study.advance(kind, phase, request, receipt, True, None)
    assert (
        verdict is None
        and "response_format" not in follow
        and "tool_choice" not in follow
    )
    recall = dict(
        step="recall", text=current["receipt"], raw_calls=[], finish="stop"
    )
    assert study.advance(kind, phase, follow, recall, True, None) == (
        None,
        "pass",
    )
    for changed, error in (
        (dict(text=json.dumps(result["obsolete"])), "wrong_value"),
        (
            dict(
                text=json.dumps(
                    dict(current, audit=dict(current["audit"], version=1234))
                )
            ),
            "wrong_value",
        ),
        (
            dict(
                text=json.dumps(
                    dict(
                        current,
                        audit=dict(
                            current["audit"], modified=int(kind == "code")
                        ),
                    )
                )
            ),
            "invalid_structure",
        ),
        (dict(text=json.dumps(dict(current, extra=True))), "invalid_structure"),
        (
            dict(text='{"status":"x",' + receipt["text"][1:]),
            "invalid_structure",
        ),
        (dict(raw_calls=call["raw_calls"]), "unwanted_call"),
        (dict(finish="length"), "truncated"),
    ):
        assert study.advance(
            kind, phase, request, dict(receipt, **changed), True, None
        ) == (None, error)


def test_tool_and_arguments_are_independent(gate):
    study = gate.study
    body, _ = study.fixture("agent", "seed")
    for call, error in (
        (action(study, "code", "seed"), "wrong_tool"),
        (action(study, "agent", "repeat"), "wrong_arguments"),
        (
            dict(step="action", text="no", raw_calls=[], finish="stop"),
            "missing_action",
        ),
    ):
        assert study.advance("agent", "seed", body, call, True, None) == (
            None,
            error,
        )
    with pytest.raises(ValueError, match="Duplicate"):
        study.parse_args('{"ticket":"x","ticket":"y"}')
    body, expected = study.fixture("agent", "negative")
    negative = dict(
        step="abstain", text="<tool_call>", raw_calls=[], finish="stop"
    )
    assert study.advance(
        "agent", "negative", body, negative, True, expected
    ) == (None, "unwanted_call")


def test_validation_only_does_not_guarantee_current_values(gate):
    """Exercise the Metal validator offline without claiming Metal generation."""
    from evoninfer.engine.backend import LocalBackend
    from evoninfer.http import RequestError

    backend = object.__new__(LocalBackend)
    study = gate.study
    body, _ = study.fixture("agent", "repeat")
    receipt, _ = study.advance(
        "agent", "repeat", body, action(study, "agent", "repeat"), True, None
    )
    snapshots = json.loads(receipt["messages"][-1]["content"])
    for source in ("current", "obsolete"):
        text = json.dumps(snapshots[source])
        assert (
            backend.visible_content(receipt, dict(content=text), True) == text
        )
        _, result = study.advance(
            "agent",
            "repeat",
            receipt,
            dict(step="receipt", text=text, raw_calls=[], finish="stop"),
            True,
            None,
        )
        assert result == (None if source == "current" else "wrong_value")
    malformed = dict(content='{"status":')
    assert (
        backend.visible_content(receipt, malformed, False)
        == malformed["content"]
    )
    with pytest.raises(RequestError, match="contract"):
        backend.visible_content(receipt, malformed, True)


def test_partial_stream_keeps_the_original_error(gate):
    from contextlib import nullcontext
    from unittest.mock import Mock

    client = Mock()
    response = Mock()
    response.iter_lines.return_value = [
        'data: {"choices":[{"delta":{"content":"  partial"}}]}',
        'data: {"error":{"code":"structured_output_invalid"}}',
        "data: [DONE]",
    ]
    client.stream.return_value = nullcontext(response)
    row = {}
    with pytest.raises(RuntimeError, match="Stream failed"):
        gate.study.ask(client, {"max_tokens": 4096}, row)
    assert row["text"] == "  partial" and not row["done"]
    assert row["stream_error"] == "structured_output_invalid"
    client.stream.assert_called_once()


def test_recorded_agent_traces_and_semantic_tampering(gate):
    path = gate.STUDY / "attempts/20261219T103229Z-14ced134"
    report = gate.audit(path)
    control = report["results"]["control"]["agent"]["jobs"]
    strict = report["results"]["strict"]["agent"]["jobs"]
    for i in (0, 1):
        assert control[i]["verdict"] == "invalid_structure"
        assert (
            control[i]["common_prefix"][1] == 11
            and control[i]["cached"][1] == 0
        )
        assert strict[i]["passed"] and strict[i]["cached"][1] == 27888
        assert strict[i]["initial"] == control[i]["initial"]
    assert report["results"]["strict"]["agent"]["late_edit"]["tok_s"] is None
    rows = gate.load(path / "cases.json")["arms"][1]["cases"]
    nested = rows[0]["calls"][1]
    value = json.loads(nested["text"])
    value["audit"]["version"] -= 1
    nested["text"] = json.dumps(value)
    with pytest.raises(ValueError, match="Continuation after terminal"):
        gate.replay(rows[0], True)
    rows[1]["calls"][1]["cached"] -= 1
    with pytest.raises(ValueError, match="token counts disagree"):
        gate.replay(rows[1], True)
    rows[2]["calls"][0]["text"] = "<tool_call>"
    with pytest.raises(ValueError, match="Incorrect terminal grade"):
        gate.replay(rows[2], True)


def test_wrong_first_action_never_gets_a_receipt_grade(gate):
    path = gate.STUDY / "attempts/20261219T103229Z-14ced134"
    report = gate.audit(path)
    assert report["retain"] is False
    for label in ("control", "strict"):
        counts = report["counts"][label]
        assert counts["selected"] == counts["arguments"] == 2
        assert counts["wrong_tool"] == 2 and counts["wrong_arguments"] == 0
        assert counts["receipts"] == 2
        for job in report["results"][label]["code"]["jobs"][:2]:
            assert job["verdict"] == "wrong_tool"
            assert job["structure"] is None and job["values"] is None
            assert job["follow_s"] == 0
    assert report["counts"]["strict"]["exact"] == 2
    assert report["counts"]["control"]["invalid_structure"] == 2
