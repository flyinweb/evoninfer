"""Test independent gates for AX-01/05 and cold AX-03 screening."""

import copy
from pathlib import Path

import pytest


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_compiled_fields

    return screen_compiled_fields


def request(text):
    field = dict(type="string", description="A mathematical expression.")
    function = dict(
        name="evaluate",
        parameters=dict(type="object", properties=dict(expr=field)),
    )
    return dict(
        messages=[dict(role="user", content=text)],
        tools=[dict(type="function", function=function)],
    )


def test_expression_requires_both_schema_and_request(trial):
    body = request("Find the roots of t^3 - 8")
    original = copy.deepcopy(body)
    result = trial.compile_request(body)
    assert result["messages"][0]["content"].endswith(trial.MATH)
    assert result["tools"] == original["tools"] and body == original
    body["tools"][0]["function"]["parameters"]["properties"]["expr"][
        "description"
    ] = "File path"
    assert trial.compile_request(body) == trial.BASE(body)
    body = request("Count these characters")
    assert trial.compile_request(body) == trial.BASE(body)


def test_explicit_policies_and_structured_output_are_untouched(trial):
    body = request('Evaluate "x^2"')
    for patch in (
        dict(tool_choice="none"),
        dict(tool_choice="required"),
        dict(response_format={"type": "json_object"}),
        dict(
            messages=[
                dict(role="system", content="Keep caret syntax."),
                *body["messages"],
            ]
        ),
    ):
        explicit = dict(body, **patch)
        assert trial.compile_request(explicit) is explicit
    assert trial.compile_request(body)["messages"][0]["content"].endswith(
        trial.MATH
    )
    assert trial.compile_request(
        request('Search for "Original Text"')
    ) == trial.grounded_request(request('Search for "Original Text"'))


def test_abstention_requires_complete_independent_rows(trial):
    import check_compiled_fields as check

    fixtures = [(str(i), request(str(i))) for i in range(30)]
    rows = [
        dict(
            id=key,
            input_sha256=trial.fingerprint(body),
            message=dict(role="assistant", content="No match."),
            finish="stop",
            reason="abstained",
        )
        for key, body in fixtures
    ]
    assert check.negatives(rows, fixtures)["eligible"]
    assert not check.negatives(rows[:-1], fixtures[:-1])["eligible"]
    rows[2].update(finish="length", reason="incomplete")
    rows[3].update(finish="tool_calls", reason="unexpected-call")
    result = check.negatives(rows, fixtures)
    assert not result["eligible"] and result["truncations"] == 1
    assert result["counts"]["unexpected-call"] == 1
    rows[3]["reason"] = "abstained"
    with pytest.raises(ValueError, match="Unmatched negative"):
        check.negatives(rows, fixtures)


def test_dense_gate_needs_both_workloads_and_lower_wall(trial):
    from check_dense_tiles import compare

    base = {
        k: dict(prompt=28000, cold_s=50, wall_s=55) for k in ("agent", "code")
    }
    faster = {k: dict(v, cold_s=48, wall_s=53) for k, v in base.items()}
    assert compare(base, faster)["advance_to_reverse_order"]
    faster["code"]["wall_s"] = 57
    assert not compare(base, faster)["advance_to_reverse_order"]
    faster["code"].update(cold_s=50, wall_s=54)
    faster["agent"]["cold_s"] = 41
    assert not compare(base, faster)["advance_to_reverse_order"]
    faster["code"]["prompt"] += 1
    with pytest.raises(ValueError, match="Mismatched tasks"):
        compare(base, faster)


def test_serial_profile_respects_caller_and_disabled_tools(trial):
    from screen_serial_actions import serial_request

    original = request("Evaluate y^2")
    assert serial_request(original)["parallel_tool_calls"] is False
    assert "parallel_tool_calls" not in original
    assert (
        serial_request(dict(original, parallel_tool_calls=True))[
            "parallel_tool_calls"
        ]
        is True
    )
    for explicit in (
        dict(original, tool_choice="none"),
        dict(original, response_format={"type": "json_object"}),
        dict(
            original,
            messages=[
                dict(role="system", content="Use these instructions"),
                *original["messages"],
            ],
        ),
    ):
        assert serial_request(explicit) is explicit


def test_reader_intercepts_do_not_turn_into_negative_passes(trial):
    import check_compiled_fields as check

    fixtures = [(str(i), request(str(i))) for i in range(30)]
    rows = [
        dict(
            id=k,
            input_sha256=trial.fingerprint(body),
            reason="abstained",
            finish="stop",
            message=dict(role="assistant", content="No match."),
        )
        for k, body in fixtures
    ]
    rows[0].update(
        error='502 {"error":{"code":"truncated_tool_call"}}',
        reason="request-error",
    )
    assert check.blocked(rows) == {"0": "truncated_tool_call"}
    assert not check.negatives(rows, fixtures)["eligible"]
    assert check.raw_failures(rows) == {"unwanted": ["0"], "truncated": ["0"]}
    rows[1].update(reason="unexpected-call", finish="length")
    rows[2].update(reason="incomplete", finish="length")
    rows[3].update(reason="request-error", error="disconnected")
    assert check.raw_failures(rows) == {
        "unwanted": ["0", "1"],
        "truncated": ["0", "1", "2"],
    }


def test_scope_is_a_paired_single_function_screen(trial):
    import screen_action_scope as scope
    from screen_serial_actions import serial_request

    original = request("Evaluate y^2")
    result = scope.scoped_request(original)
    assert result["messages"][0]["content"] == scope.SCOPE
    assert result["parallel_tool_calls"] is False
    assert (
        result["tools"] == original["tools"] and len(original["messages"]) == 1
    )
    for body in (
        dict(original, tools=original["tools"] * 2),
        dict(original, parallel_tool_calls=True),
        dict(original, response_format={"type": "json_object"}),
        dict(original, tool_choice="none"),
    ):
        assert scope.scoped_request(body) == serial_request(body)


def test_scope_cannot_hide_lost_calls_or_wrong_order(trial, monkeypatch):
    import screen_action_scope as scope

    fixtures, rows = [], []
    for i in range(30):
        for arm in (True, False):
            key = str(i)
            expected = {"evaluate": {"expr": ["x"]}} if i < 15 else None
            body = request(key)
            fixtures.append((key, expected, arm, body))
            message = dict(role="assistant", content="No match.")
            if expected:
                message["tool_calls"] = [
                    dict(
                        type="function",
                        id="one",
                        function=dict(
                            name="evaluate", arguments='{"expr":"x"}'
                        ),
                    )
                ]
            rows.append(
                dict(
                    id=key,
                    scoped=arm,
                    input_sha256=trial.fingerprint(body),
                    finish="tool_calls" if expected else "stop",
                    message=message,
                    reason="pass" if expected else "abstained",
                )
            )
    monkeypatch.setattr(scope, "fixtures", lambda: fixtures)
    assert scope.compare(rows)["advance"]
    with pytest.raises(ValueError):
        scope.compare(rows[::-1])
    rows[0].update(reason="request-error", error="offline")
    report = scope.compare(rows)
    assert not report["advance"] and report["lost_positive"] == ["0"]


def test_crossover_does_not_pool_away_a_failed_order(
    trial, tmp_path, monkeypatch
):
    import check_wide_crossover as check
    from perf_journal import save, sha

    first = tmp_path / "first/attempts/one"
    second = tmp_path / "second/attempts/two"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    monkeypatch.setattr(check, "ROOT", tmp_path)
    hashes = dict(module="a", base="b")
    receipt = dict(
        inputs_sha256=hashes,
        hardware={"chip": "Apple M2 Max"},
        os_build="same",
        command=["wide", "ba"],
        ended_at="2026-12-19T12:00:00Z",
    )
    save(first / "receipt.json", receipt)
    save(first / "cases.json", {})
    save(tmp_path / "checker.json", {})
    files = dict(
        prior="first/attempts/one/cases.json",
        prior_receipt="first/attempts/one/receipt.json",
        crossover="checker.json",
    )
    save(second.parent.parent / "plan.json", dict(inputs=files))
    after = dict(
        receipt,
        command=["wide", "ab"],
        started_at="2026-12-19T13:00:00Z",
        inputs_sha256=dict(
            hashes, **{k: sha(tmp_path / v) for k, v in files.items()}
        ),
    )
    save(second / "receipt.json", after)

    def run(ratio, passed):
        def job(seconds):
            return dict(
                prompt=27703, tokens=64, cold_s=seconds, wall_s=seconds + 2
            )

        return dict(
            journal_eligible=True,
            advance_to_reverse_order=passed,
            arms={
                name: dict(jobs={k: job(s) for k in ("agent", "code")})
                for name, s in (("base", 50), ("wide", 50 * ratio))
            },
        )

    results = {first: run(0.90, True), second: run(1.01, False)}
    monkeypatch.setattr(check, "audit", results.__getitem__)
    report = check.check(second)
    assert report["pooled_reduction_by_job"]["agent"]["cold_s"] > 0.03
    assert not report["passes_both_orders"]
    results[second] = run(0.95, True)
    assert check.check(second)["passes_both_orders"]
    after["inputs_sha256"]["module"] = "changed"
    save(second / "receipt.json", after)
    with pytest.raises(ValueError, match="Mismatched hardware"):
        check.check(second)
