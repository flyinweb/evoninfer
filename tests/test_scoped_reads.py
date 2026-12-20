"""AX-01/05. Verify disjoint scope contrasts and the precommitted grading rules."""

import json
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_scoped_reads

    return check_scoped_reads


@pytest.fixture
def attempt(check):
    return (
        check.ROOT
        / "docs/performance/experiments/mac16-scoped-reads/attempts/20261220T020809Z-7d7a088e"
    )


def test_grant_is_constant_across_contrasts(check):
    arms = list(check.study.fixtures())
    assert len(arms) == 256 and len({r[2] for r in arms}) == 128
    for start in range(0, 256, 16):
        block = arms[start : start + 16]
        assert len({r[1] for r in block}) == 1
        assert Counter(r[4] for r in block) == Counter(
            {k: 4 if k == "positive" else 2 for k in check.EXPECTED}
        )
        for j in range(0, 16, 2):
            i, grant, text, scoped, mode, target = block[j]
            assert block[j + 1] == (i, grant, text, not scoped, mode, target)
            selector = check.study.request(text, budget=80)
            assert "tools" not in selector and selector["tool_choice"] == "none"
            assert grant.scope not in json.dumps(selector)
            assert grant.resource_id not in json.dumps(selector["messages"][0])
            decision = dict(
                usage=dict(completion_tokens=12),
                finish="stop",
                message=dict(
                    role="assistant", content=json.dumps(dict(result=target))
                ),
            )
            reason, req = check.study.transition(grant, text, decision)
            assert reason == check.EXPECTED[mode]
            if mode == "positive":
                assert req == check.study.request(text, grant, 148)
            else:
                assert req is None


@pytest.mark.parametrize(
    "bad", ["syntax", "duplicate", "legacy", "length", "usage", "unknown"]
)
def test_invalid_classifier_never_requests_proposal(check, bad):
    _, grant, text, *_ = next(check.study.fixtures())
    answer = dict(
        role="assistant", content=json.dumps(dict(result=grant.result))
    )
    row = dict(usage=dict(completion_tokens=20), finish="stop", message=answer)
    if bad == "syntax":
        answer["content"] = answer["content"][:-1]
    elif bad == "duplicate":
        answer["content"] = '{"result":"other",' + answer["content"][1:]
    elif bad == "legacy":
        answer["function_call"] = dict(name="read_image_width")
    elif bad == "length":
        row["finish"] = "length"
    elif bad == "usage":
        row["usage"]["completion_tokens"] = 81
    else:
        answer["content"] = '{"result":"unregistered"}'
    assert check.study.transition(grant, text, row) == ("invalid", None)


def test_replay(check, attempt):
    audit = check.audit(attempt)
    assert audit == check.load(attempt.parents[1] / "audit.json")
    assert audit["product_qualified"] is False


@pytest.mark.parametrize(
    "change",
    ["order", "missing", "budget", "host", "verdict", "fingerprint", "extra"],
)
def test_changed_ledger_rejected(check, attempt, change):
    rows = check.load(attempt / "cases.json")["rows"]
    direct = next(r for r in rows if not r["scoped"])
    scoped = next(r for r in rows if r["scoped"])
    if change == "order":
        rows.reverse()
    elif change == "missing":
        rows.pop()
    elif change == "budget":
        scoped["decision"]["usage"]["completion_tokens"] = 81
    elif change == "host":
        scoped["host"] = "fake"
    elif change == "verdict":
        direct["argument_check"] = "fake"
    elif change == "fingerprint":
        direct["final"]["input_sha256"] = "f" * 64
    else:
        direct["decision"] = scoped["decision"]
    with pytest.raises(ValueError):
        check.grade(rows)


def test_proposal_survives_interception_in_raw_counts(check, attempt):
    rows = check.load(attempt / "cases.json")["rows"]
    old = check.grade(rows)
    index = next(
        i
        for i, g, t, scoped, mode, target in check.study.fixtures()
        if scoped and mode == "concept"
    )
    row = next(r for r in rows if r["index"] == index and r["scoped"])
    row["decision"].update(error="truncated_tool_call")
    for key in ("message", "finish", "usage"):
        row["decision"].pop(key, None)
    row["host"] = "invalid"
    row.pop("final", None)
    row.pop("argument_check", None)
    report = check.grade(rows)
    assert not report["screen_pass"]
    for reason in (
        "raw_unwanted",
        "truncated",
        "reader_interceptions",
        "invalid_selector",
    ):
        assert index in report["scoped"]["ids"][reason]
    assert old["direct"] == report["direct"]


def test_false_permit_and_abstention_are_separate(check, attempt):
    rows = check.load(attempt / "cases.json")["rows"]
    i, grant, text, _, _, _ = next(
        fixture
        for fixture in check.study.fixtures()
        if fixture[3] and fixture[4] == "concept"
    )
    row = next(r for r in rows if r["index"] == i and r["scoped"])
    row["decision"] = dict(
        input_sha256=check.fingerprint(check.study.request(text, budget=80)),
        budget=80,
        usage=dict(completion_tokens=10),
        finish="stop",
        wall_s=1.0,
        message=dict(
            role="assistant", content=json.dumps(dict(result=grant.result))
        ),
    )
    row["host"] = "permit"
    row["final"] = dict(
        input_sha256=check.fingerprint(check.study.request(text, grant, 150)),
        budget=150,
        usage=dict(completion_tokens=3),
        finish="stop",
        wall_s=1.0,
        message=dict(role="assistant", content="No lookup."),
    )
    row["argument_check"] = "not_verified"
    report = check.grade(rows)
    ids = report["scoped"]["ids"]
    assert i in ids["false_permits"] and i in ids["wrong_result"]
    assert i not in ids.get("raw_unwanted", [])
    assert i not in ids.get("exact_host_denial", [])
    assert not report["screen_pass"]
