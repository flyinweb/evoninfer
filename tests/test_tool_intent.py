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


def test_translation_design_is_matched_and_balanced(study):
    import screen_intent_transfer as transfer

    items = list(transfer.fixtures())
    assert (
        len(items) == len({study.fingerprint(b) for _, _, _, b in items}) == 96
    )
    original = {
        study.fingerprint(b)
        for _, _, contract, b in study.fixtures()
        if contract
    }
    assert original <= {
        study.fingerprint(b) for _, _, example, b in items if not example
    }
    for lang in ("en/", "zh/"):
        for use in (True, False):
            orders = [
                a
                for k, e, a, _ in items[::2]
                if k.startswith(lang) and bool(e) == use
            ]
            assert len(orders) == 12 and sum(orders) == 6
    for i in range(0, 96, 4):
        quartet = items[i : i + 4]
        assert (
            len({study.fingerprint(b["tools"]) for _, _, _, b in quartet}) == 1
        )
        assert len({study.fingerprint(e) for _, e, _, _ in quartet}) == 1
        assert (
            len({b["messages"][-1]["content"] for _, _, _, b in quartet}) == 2
        )
        for key, _, example, b in quartet:
            assert (
                b["messages"][0]["content"].endswith(transfer.EXAMPLE)
                is example
            )
            assert any(
                "\u4e00" <= c <= "\u9fff" for c in b["messages"][-1]["content"]
            ) == key.startswith("zh/")


def test_translation_report_rejects_changed_arms_and_missing_rows(study):
    import screen_intent_transfer as transfer

    rows = perfect(transfer)
    assert all(r["pairs"] == 12 for r in transfer.compare(rows).values())
    neg = next(
        r
        for r in rows
        if r["id"].startswith("zh/")
        and r["scoped"]
        and r["reason"] == "abstained"
    )
    neg.update(finish="length", reason="incomplete")
    group = transfer.compare(rows)["zh/example"]
    assert group["pairs"] == group["abstained"] == 11
    assert group["truncated"] == 1 and group["unsolicited"] == 0
    with pytest.raises(ValueError):
        transfer.compare(rows[:-1])
    neg["scoped"] = False
    with pytest.raises(ValueError, match="policy"):
        transfer.compare(rows)


def test_tool_locale_changes_only_description(study):
    import screen_tool_locale as locale

    original = {x[0] for x in study.PAIRS}
    items = list(locale.fixtures())
    assert (
        len(items) == len({study.fingerprint(b) for _, _, _, b in items}) == 80
    )
    assert not original.intersection(
        key.split("/")[1] for key, _, _, _ in items
    )
    for lang in ("en/", "zh/"):
        for intent in ("/use", "/skip"):
            first = [
                a
                for k, _, a, _ in items[::2]
                if k.startswith(lang) and k.endswith(intent)
            ]
            assert len(first) == 10 and sum(first) == 5
    for start in range(0, 80, 8):
        block = items[start : start + 8]
        assert len({study.fingerprint(b["tools"]) for _, _, _, b in block}) == 2
        for left, right in zip(block[::2], block[1::2], strict=True):
            assert left[:2] == right[:2] and left[2] != right[2]
            a, b = left[-1], right[-1]
            assert dict(a, tools=None) == dict(b, tools=None)
            fn, other = [x["tools"][0]["function"] for x in (a, b)]
            assert dict(fn, description=None) == dict(other, description=None)
            assert fn["description"] != other["description"]
            en, zh = (other, fn) if left[2] else (fn, other)
            assert (
                en["description"].split("'")[1]
                == zh["description"].split("“")[1].split("”")[0]
            )


def test_locale_grading_preserves_failures(study):
    import screen_tool_locale as locale

    rows = perfect(locale)
    assert all(v["pairs"] == 10 for v in locale.compare(rows).values())
    neg = next(
        r
        for r in rows
        if r["id"].startswith("zh/")
        and r["scoped"]
        and r["reason"] == "abstained"
    )
    neg.update(finish="length", reason="incomplete")
    summary = locale.compare(rows)
    assert summary["zh/zh"]["pairs"] == 9
    assert summary["zh/zh"]["truncated"] == 1
    assert summary["zh/en"]["pairs"] == 10
    with pytest.raises(ValueError):
        locale.compare(rows[:-1])
    neg["input_sha256"] = "stale"
    with pytest.raises(ValueError, match="verdict"):
        locale.compare(rows)
