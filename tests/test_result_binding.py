"""AX-01/05. Verify blind intent extraction and independent receipt grading."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_result_binding

    return check_result_binding


def response(choice):
    return dict(
        message=dict(content=json.dumps(choice)),
        finish="stop",
        usage=dict(completion_tokens=24),
    )


def test_registry_visibility_and_pairing(check):
    arms = list(check.study.fixtures())
    assert (
        len(arms) == 168 and len({check.fingerprint(r[-1]) for r in arms}) == 84
    )
    for i, _, mode, target, installed, identifier, split, body in arms:
        if not split:
            continue
        binding = check.study.binding
        intent = binding.intent(body)
        assert "tools" not in intent and intent["max_tokens"] == 80
        if mode == "different":
            matching = arms[2 * (i - 1)][-1]
            assert matching["tools"] != body["tools"]
            assert binding.intent(matching) == intent
        row = response(dict(result=target, resource_id=identifier))
        step, second = check.study.next_request(body, installed, row)
        assert second["max_tokens"] == 136
        if mode == "available":
            assert step == "proposal" and second == dict(body, max_tokens=136)
        else:
            assert step == "receipt" and "tools" not in second
            assert second["messages"][-2] == dict(
                role="assistant", content=row["message"]["content"]
            )


@pytest.mark.parametrize(
    "error",
    [
        "id",
        "unknown",
        "length",
        "duplicate",
        "budget",
        "catalog",
        "explicit",
        "multi",
    ],
)
def test_no_fallback_to_dispatch(check, error):
    _, _, _, target, installed, identifier, _, body = next(
        check.study.fixtures()
    )
    row = response(dict(result=target, resource_id=identifier))
    if error == "id":
        row = response(dict(result=target, resource_id="XFR-771"))
    elif error == "unknown":
        row = response(dict(result="not_a_result", resource_id=identifier))
    elif error == "length":
        row["finish"] = "length"
    elif error == "duplicate":
        row["message"]["content"] = (
            '{"result":"other",' + row["message"]["content"][1:]
        )
    elif error == "budget":
        row["usage"]["completion_tokens"] = 81
    elif error == "catalog":
        body["tools"][0]["function"]["name"] = "write"
    elif error == "explicit":
        body["tool_choice"] = "none"
    else:
        body["messages"][0]["content"] += " Compare with XFR-999."
    step, request = check.study.next_request(body, installed, row)
    assert step != "proposal" and (request is None or "tools" not in request)


def test_exact_argument_string(check):
    _, _, _, _, installed, identifier, _, body = next(check.study.fixtures())
    fn = dict(
        name="read_" + installed,
        arguments=json.dumps(dict(resource_id=identifier)),
    )
    row = dict(
        finish="tool_calls",
        message=dict(tool_calls=[dict(type="function", function=fn, id="id")]),
    )
    assert check.exact_call(row, body, identifier)
    for invalid in (
        '{"resource_id":1}',
        '{"resource_id":"a","resource_id":"XFR-5176"}',
        '{"resource_id":"XFR-5176","extra":true}',
    ):
        fn["arguments"] = invalid
        assert not check.exact_call(row, body, identifier)


@pytest.fixture
def attempt(check):
    return (
        check.ROOT
        / "docs/performance/experiments/mac16-result-binding/attempts/20261220T004004Z-0b187e0a"
    )


def test_screen_matches_ledger(check, attempt):
    result = check.audit(attempt)
    assert result == check.load(attempt.parents[1] / "audit.json")
    assert not result["product_qualified"]


@pytest.mark.parametrize(
    "mutation", ["reorder", "missing", "transition", "budget", "identity"]
)
def test_no_lost_case_or_unused_stage(check, attempt, mutation):
    rows = check.load(attempt / "cases.json")["rows"]
    if mutation == "reorder":
        rows.reverse()
    elif mutation == "missing":
        rows.pop()
    elif mutation == "transition":
        rows[1]["step"] = "other"
    elif mutation == "budget":
        rows[0]["final"]["usage"]["completion_tokens"] = 161
    else:
        rows[1]["decision"]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        check.grade(rows)


def test_intercepted_partial_proposal_counts_as_unwanted(check, attempt):
    rows = check.load(attempt / "cases.json")["rows"]
    row = next(r for r in rows if r["index"] == 1 and not r["split"])
    row["final"]["error"] = "truncated_tool_call"
    report = check.grade(rows)["direct"]
    for key in ("raw_unwanted", "truncated", "intercepted", "errors"):
        assert 1 in report["ids"][key]
    assert 1 not in report["ids"].get("different", [])
