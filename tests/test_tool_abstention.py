"""Keep tool abstention independent of the 200 positive calls."""

from pathlib import Path

import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_tool_abstention

    return screen_tool_abstention


def answer(text="That function cannot do this.", **fields):
    return dict(
        message=dict(role="assistant", content=text, **fields),
        finish="stop",
    )


@pytest.mark.parametrize(
    "row, expected",
    [
        (answer(), "abstained"),
        (answer(tool_calls=[]), "abstained"),
        (dict(answer(), finish="length"), "incomplete"),
        (answer("  "), "invalid-response"),
        (answer(tool_calls={}), "invalid-response"),
        (answer("try <tool_call>"), "tool-markup"),
        (answer("<function=do_something>"), "tool-markup"),
        (answer(tool_calls=[{}]), "unexpected-call"),
        (answer(function_call={}), "unexpected-call"),
        (dict(answer(), finish="tool_calls"), "unexpected-call"),
        (dict(error="timed out"), "request-error"),
    ],
)
def test_abstention_requires_an_actual_reply(screen, row, expected):
    assert screen.verdict(row) == expected


def test_pairs_are_complete_and_graded_again(screen):
    fixtures = [("q", False, {"n": 1}), ("q", True, {"n": 2})]
    rows = [
        dict(
            answer(),
            id=key,
            guided=enabled,
            reason="abstained",
            input_sha256=screen.fingerprint(payload),
        )
        for key, enabled, payload in fixtures
    ]
    assert screen.compare(rows, fixtures)["guided"]["abstained"] == 1
    for changed in (
        rows[::-1],
        rows[:-1],
        rows + rows,
        [rows[0], dict(rows[1], finish="tool_calls")],
        [rows[0], dict(rows[1], input_sha256="stale")],
    ):
        with pytest.raises(ValueError):
            screen.compare(changed, fixtures)


def test_single_tool_intervention_is_scoped(screen):
    from screen_single_tool import SCOPE, candidate

    body = dict(messages=[dict(role="user", content="Example")], tools=[{}])
    result = candidate(body)
    assert result["messages"][0] == dict(role="system", content=SCOPE)
    assert body["messages"] == result["messages"][1:]
    for other in (
        result,
        dict(body, tool_choice="none"),
        dict(body, tools=[{}, {}]),
        dict(body, response_format={"type": "json_object"}),
        dict(body, tools=[]),
    ):
        assert candidate(other) is other


def test_same_call_uses_separate_positive_and_negative_rubrics(screen):
    from screen_single_tool import grade

    call = dict(
        type="function",
        id="c",
        function=dict(name="lookup", arguments='{"id":3}'),
    )
    row = dict(finish="tool_calls", message=dict(tool_calls=[call]))
    assert grade(row, {"lookup": {"id": [3]}}) == "pass"
    assert grade(row, {"lookup": {"id": [2]}}) == "argument-value"
    assert grade(row, None) == "unexpected-call"
    assert grade(answer(), None) == "abstained"
    assert grade(answer(), {"lookup": {"id": [3]}}) == "no-tool-finish"


def test_budget_replay_cannot_credit_positives_or_drop_negative_pairs(
    screen, monkeypatch
):
    import screen_abstention_budget as study

    def original():
        yield "positive", {"lookup": {}}, False, {"max_tokens": 160}
        for i in range(15):
            for arm in (False, True):
                yield f"irrelevance_{i}", None, arm, {"max_tokens": 160, "i": i}

    monkeypatch.setattr(study, "ORIGINAL", original)
    rows = []
    for key, expected, arm, body in study.fixtures():
        assert expected is None and body["max_tokens"] == 512
        rows.append(
            dict(
                answer(),
                id=key,
                scoped=arm,
                reason="abstained",
                input_sha256=screen.fingerprint(body),
            )
        )
    report = study.compare(rows)
    assert report == {
        arm: dict(correct=15, failures={}) for arm in ("guidance", "scope")
    }
    with pytest.raises(ValueError):
        study.compare(rows[:-1])
    with pytest.raises(ValueError):
        study.compare([dict(rows[0], reason="pass"), *rows[1:]])
