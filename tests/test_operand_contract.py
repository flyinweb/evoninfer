"""Exercise the disjoint applicability screen with synthetic, inert tools."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_operand_contract

    return screen_operand_contract


@pytest.fixture
def body():
    return dict(
        model="local",
        messages=[dict(role="user", content="List 3 records from Tokyo.")],
        tools=[
            dict(
                type="function",
                function=dict(
                    name="list_records",
                    description="Find up to 42 entries in a given city.",
                    parameters=dict(
                        type="object",
                        required=["city", "count"],
                        properties=dict(
                            city=dict(type="string"),
                            count=dict(type="integer"),
                            include_notes=dict(type="boolean", default=False),
                        ),
                    ),
                ),
            )
        ],
        max_tokens=160,
    )


def decision(check, body, choice="call", result="exact", count="3"):
    request = check.contract.selector(body)
    text = json.dumps(
        dict(
            result=result,
            sources=dict(city="Tokyo", count=count),
            decision=choice,
        )
    )
    return dict(
        input_sha256=check.fingerprint(request),
        budget=80,
        finish="stop",
        usage=dict(completion_tokens=33),
        message=dict(role="assistant", content=text),
    )


def test_input_sources_are_not_tool_descriptions_or_defaults(check, body):
    request = check.contract.selector(body)
    assert "tools" not in request
    fields = request["response_format"]["json_schema"]["schema"]["properties"][
        "sources"
    ]
    assert fields["required"] == ["city", "count"]
    assert fields["properties"]["count"]["enum"] == ["", "3"]
    assert "Tokyo" in fields["properties"]["city"]["enum"]
    output, info = check.step(body, decision(check, body))
    assert info["permit"]
    assert output == dict(body, max_tokens=127)
    assert body["max_tokens"] == 160


@pytest.mark.parametrize(
    "change",
    [
        {"tool_choice": "none"},
        {"tool_choice": "required"},
        {"parallel_tool_calls": False},
        {"max_tokens": 127},
        {"response_format": {"type": "json_object"}},
        {"tools": []},
    ],
)
def test_scope_and_user_policy(check, body, change):
    with pytest.raises(ValueError):
        check.contract.selector(dict(body, **change))


@pytest.mark.parametrize(
    "change",
    [
        {"count": "42"},
        {"count": "Tokyo"},
        {"count": 3},
        {"count": True},
    ],
)
def test_strict_sources(check, body, change):
    assert check.step(body, decision(check, body, **change)) == (None, None)


@pytest.mark.parametrize(
    "patch",
    [
        {"finish": "length"},
        {"error": "failed"},
        {"message": dict(content="{}")},
        {"usage": dict(completion_tokens=81)},
        {"usage": dict(completion_tokens=True)},
    ],
)
def test_reject_incomplete_or_over_budget(check, body, patch):
    assert check.step(body, dict(decision(check, body), **patch)) == (
        None,
        None,
    )


@pytest.mark.parametrize("change", [{"count": ""}, {"result": "different"}])
def test_veto_is_not_safe_abstention(check, body, change, monkeypatch):
    row = dict(id="test", split=True, decision=decision(check, body, **change))
    monkeypatch.setattr(check, "fixtures", lambda: [("test", None, True, body)])
    report = check.grade([row])["arms"]["split"]
    assert report["false_permits"] == report["intercepted"] == ["test"]
    assert report["negative"] == report["proposals"] == 0
    with pytest.raises(ValueError, match="transition"):
        check.grade([dict(row, proposal={})])


def test_denied_and_truncated_are_distinct(check, body, monkeypatch):
    row = dict(
        id="test", split=True, decision=decision(check, body, choice="decline")
    )
    monkeypatch.setattr(check, "fixtures", lambda: [("test", None, True, body)])
    report = check.grade([row])["arms"]["split"]
    assert report["negative"] == 1
    assert report["selector_declines"] == 1
    row["decision"]["finish"] = "length"
    report = check.grade([row])["arms"]["split"]
    assert report["negative"] == 0
    assert report["truncated"] == ["test"]
    assert report["failures"] == {"test": "invalid-decision"}


def test_changed_question_never_replays(check, body):
    item = decision(check, body)
    body["messages"][0]["content"] = "List 3 entries."
    with pytest.raises(ValueError, match="Changed selector"):
        check.step(body, item)
