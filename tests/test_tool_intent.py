"""Protect the matched agent intent screen from leakage and scoring drift."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_tool_intent

    return screen_tool_intent


def perfect(study):
    rows = []
    for case, expected, contract, body in study.fixtures():
        message = dict(role="assistant", content="No suitable tool.")
        if expected:
            name, args = next(iter(expected.items()))
            function = dict(
                name=name,
                arguments=json.dumps({k: v[0] for k, v in args.items()}),
            )
            message = dict(
                role="assistant",
                tool_calls=[dict(type="function", id="id", function=function)],
            )
        rows.append(
            dict(
                id=case,
                scoped=contract,
                input_sha256=study.fingerprint(body),
                finish="tool_calls" if expected else "stop",
                message=message,
                reason="pass" if expected else "abstained",
            )
        )
    return rows


def test_only_description_changes_and_order_balances(study):
    items = list(study.fixtures())
    assert len(items) == 48
    assert len({study.fingerprint(b) for _, _, _, b in items}) == 48
    for start in range(0, 48, 4):
        quartet = items[start : start + 4]
        assert {x[0].rsplit("-", 1)[1] for x in quartet} == {"use", "skip"}
        for arm in (True, False):
            left, right = [b for _, _, a, b in quartet if a == arm]
            assert left["tools"] == right["tools"]
            assert left["messages"][-1] != right["messages"][-1]
        for left, right in (quartet[:2], quartet[2:]):
            assert left[:2] == right[:2]
            a, b = left[-1], right[-1]
            assert dict(a, tools=None) == dict(b, tools=None)
            fn, other = [x["tools"][0]["function"] for x in (a, b)]
            assert dict(fn, description=None) == dict(other, description=None)
            assert fn["description"] != other["description"]
    for half in (items[:24], items[24:]):
        for use in (True, False):
            assert sum(a for _, e, a, _ in half[::2] if bool(e) == use) == 3


def test_no_credit_for_truncation_or_unwanted_call(study):
    rows = perfect(study)
    assert study.compare(rows)["plain"]["pairs"] == 12
    pos = next(r for r in rows if r["reason"] == "pass")
    first, second = [
        r for r in rows if not r["scoped"] and r["reason"] == "abstained"
    ][:2]
    first.update(finish="length", reason="incomplete")
    second.update(
        message=pos["message"], finish="tool_calls", reason="unexpected-call"
    )
    report = study.compare(rows)
    assert report["plain"]["truncated"] == report["plain"]["unsolicited"] == 1
    assert report["plain"]["pairs"] == 10
    assert report["contract"]["pairs"] == 12
    with pytest.raises(ValueError):
        study.compare(rows[:-1])
    first["reason"] = "abstained"
    with pytest.raises(ValueError, match="verdict"):
        study.compare(rows)
