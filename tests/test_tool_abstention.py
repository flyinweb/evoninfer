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
