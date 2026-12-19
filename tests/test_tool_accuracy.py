"""First-call quality gates and the boundary of experimental weight edits."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import tool_accuracy

    return tool_accuracy


def call(args):
    return dict(
        finish="tool_calls",
        tool_calls=[
            dict(
                id="a",
                type="function",
                function=dict(name="book_trip", arguments=args),
            )
        ],
    )


def test_nested_alternatives_are_not_array_arguments(gate):
    expected = {
        "book.trip": {
            "range": [{"min": [10, 11], "max": [20]}],
            "flag": [True, ""],
            "order": [[2, 1]],
        }
    }
    good = dict(range=dict(min=11, max=20), order=[2, 1])
    assert gate.verdict(call(json.dumps(good)), expected) == "pass"
    for change in [
        dict(range={"min": [11], "max": [20]}),
        dict(range={"min": 11}),
        dict(range={"min": 11, "max": 20, "id": 1}),
        dict(order=[1, 2]),
        dict(flag=1),
        dict(flag="True"),
        dict(note=""),
    ]:
        assert (
            gate.verdict(call(json.dumps({**good, **change})), expected)
            != "pass"
        )


def test_logged_status_cannot_override_a_failed_call(gate):
    truth = {"book.trip": {"a": [1]}}
    actual = call('{"a":1}')
    for row in [
        dict(actual, error="timeout"),
        dict(actual, finish="stop"),
        dict(actual, tool_calls=actual["tool_calls"] * 2),
        call('{"a":0,"a":1}'),
        call("{"),
        call({}),
        dict(actual, tool_calls=None),
    ]:
        assert gate.verdict(dict(row, reason="pass"), truth) != "pass"


def test_first_attempt_floor_and_identity(gate):
    import tool_qualification as policy

    expected = [
        (str(i), {"prompt": i}, {"book.trip": {"a": [1]}}) for i in range(200)
    ]
    rows = [
        dict(call('{"a":1}'), id=key, fixture_sha256=gate.fingerprint(body))
        for key, body, _ in expected
    ]
    assert policy.MINIMUM == 186 and policy.PERCENT == 93
    assert not policy.score(rows[:25], expected)["eligible"]
    assert not policy.score(rows[:-1], expected)["eligible"]
    for i in range(14):
        rows[i]["error"] = "timeout"
    boundary = policy.score(rows, expected)
    assert boundary["correct"] == boundary["required"] == 186
    assert boundary["eligible"]
    policy.require_eligible(boundary)
    assert not policy.unreachable(policy.score(rows[:25], expected))
    legacy = gate.score(rows, expected)
    assert legacy["required"] == 198 and not legacy["eligible"]
    old_inputs = {"measure": policy.LEGACY_MEASURE}
    new_inputs = {
        "measure": "new",
        "qualification": policy.sha(Path(policy.__file__)),
    }
    with pytest.raises(ValueError, match="qualification policy"):
        policy.verify(rows, expected, boundary, {})
    assert policy.verify(rows, expected, legacy, old_inputs) == boundary
    assert policy.verify(rows, expected, boundary, new_inputs) == boundary
    for recorded, inputs in [
        (legacy, new_inputs),
        (boundary, old_inputs),
        (dict(legacy, correct=187), old_inputs),
    ]:
        with pytest.raises(ValueError, match="Invalid recorded score"):
            policy.verify(rows, expected, recorded, inputs)
    rows[14]["error"] = "timeout"
    below = policy.score(rows, expected)
    assert below["correct"] == 185 and not below["eligible"]
    with pytest.raises(ValueError, match=r"185/200.*186/200 .*93%"):
        policy.require_eligible(below)
    assert policy.unreachable(policy.score(rows[:25], expected))
    with pytest.raises(ValueError):
        policy.score([rows[1], *rows[1:]], expected)
    with pytest.raises(ValueError):
        policy.score(rows + [rows[0]], expected)


def test_precision_boundaries(gate):
    from build_mixed_qwen import policy

    for i in range(41):
        assert policy(f"blk.{i}.ffn_gate_inp.weight", True) is None
        assert policy(f"blk.{i}.ffn_down_exps.weight", True) is None
        expected = (
            "IQ2_XS"
            if i < 24
            else "IQ2_S"
            if i < 32
            else "IQ3_XXS"
            if i < 40
            else None
        )
        assert (
            policy(f"blk.{i}.ffn_down_exps.weight", True, residual=True)
            == expected
        )
        assert policy(f"blk.{i}.ffn_gate_shexp.weight", True) == (
            "Q8_0" if i < 40 else None
        )
        name = f"blk.{i}.ffn_up_exps.weight"
        assert policy(name, False) == ("IQ2_XXS" if i < 8 else None)
        assert policy(name, True) == (
            "IQ2_XXS" if i < 8 else "refit" if i < 24 else None
        )


def test_policy_keeps_user_messages_and_never_forces_tool_use(gate):
    from screen_tool_policy import guide

    body = dict(
        messages=[dict(role="user", content="Book my trip")], tools=[{}]
    )
    guided = guide(body)
    assert guided["messages"][0]["role"] == "system"
    assert guided["messages"][1:] == body["messages"]
    assert "tool_choice" not in guided
    for other in (
        guided,
        dict(body, tool_choice="none"),
        dict(body, tools=[]),
        dict(
            body,
            messages=[*body["messages"], dict(role="tool", content="done")],
        ),
    ):
        assert guide(other) is other


def test_pair_audit_exposes_churn_at_unchanged_accuracy(gate):
    from compare_tool_calls import compare

    before = {
        "a": "pass",
        "b": "function",
        "c": "missing-argument",
        "d": "pass",
    }
    after = {"b": "pass", "a": "argument-value", "c": "function", "d": "pass"}
    result = compare(before, after)
    assert result["net_correct"] == 0
    assert result["recovered"] == ["b"]
    assert result["regressed"] == ["a"]
    assert result["both_failed"] == ["c"]
    with pytest.raises(ValueError, match="Mismatched cases"):
        compare(before, {"a": "pass"})


def test_arm_binding_respects_frozen_argument_order(gate):
    from check_tool_accuracy import matches_arm

    start = [".venv/bin/python", "-u"]
    policy = start + ["scripts/screen_tool_policy.py", "{output}"]
    mixed = start + ["scripts/screen_mixed_tools.py"]
    assert matches_arm(policy, "control")
    assert not matches_arm(policy, "expert")
    assert matches_arm(policy + ["expert"], "expert")
    assert not matches_arm(policy + ["expert"], "residual")
    assert matches_arm(mixed + ["residual", "{output}"], "residual")
    assert not matches_arm(mixed + ["{output}", "residual"], "residual")
    assert not matches_arm(policy + ["other"], "other")


def test_residual_changes_exactly_the_declared_projections(gate):
    from check_tool_accuracy import check_residual

    root = Path(__file__).resolve().parents[1] / "docs/performance/experiments"
    control = json.loads((root / "mac16-mixed-expert/recipe.json").read_text())
    changed = json.loads((root / "mac16-residual/recipe.json").read_text())
    check_residual(changed, control)
    for bad in (
        dict(changed, bytes=changed["bytes"] + 1),
        dict(changed, refits={}),
        dict(changed, promoted=control["promoted"]),
    ):
        with pytest.raises(ValueError, match="Unplanned"):
            check_residual(bad, control)


def test_hindsight_bound_never_selects_or_rescores_answers(gate):
    from tool_coverage import coverage

    a = {"x": "pass", "y": "function", "z": "argument-value"}
    b = {"z": "argument-value", "x": "function", "y": "pass"}
    c = {"x": "pass", "y": "function", "z": "no-tool-finish"}
    report = coverage({"a": a, "b": b, "c": c})
    assert report["hindsight_upper_bound"] == 2
    assert report["passed_by_n_arms"] == {0: 1, 1: 1, 2: 1}
    assert report["passed_by_only_one"] == {"a": [], "b": ["y"], "c": []}
    assert report["never_passed"] == {
        "z": {"argument-value": 2, "no-tool-finish": 1}
    }
    for invalid in (
        {"a": a},
        {"a": a, "b": dict(b, extra="pass")},
        {"a": {}, "b": {}},
    ):
        with pytest.raises(ValueError):
            coverage(invalid)
