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


@pytest.mark.parametrize(
    "eligible,abstained,error",
    [
        (False, True, "requires 186"),
        (True, False, "Abstention or truncation"),
        (True, True, "Source diagnostic only"),
    ],
)
def test_guarded_quality_does_not_approve_product(
    check, monkeypatch, tmp_path, eligible, abstained, error
):
    import check_tool_accuracy as acceptance
    import guarded_tool_cohort

    attempt = tmp_path / "attempts" / "test"
    attempt.mkdir(parents=True)
    (tmp_path / "plan.json").write_text('{"workload":"mac16-guarded-tools-v1"}')
    monkeypatch.setattr(
        acceptance, "read_receipt", lambda *args: ("complete", "hash")
    )
    report = dict(
        score=dict(correct=186 if eligible else 185, eligible=eligible),
        raw_negative={},
        intercepted={},
        cohort_pass=abstained,
    )
    monkeypatch.setattr(guarded_tool_cohort, "audit", lambda path: report)
    with pytest.raises(ValueError, match=error):
        acceptance.check(attempt)


def test_guarded_first_responses_reproduce_failures_without_live_bfcl(check):
    from collections import Counter

    import check_compiled_fields as base

    studies = check.ROOT / "docs/performance/experiments"
    guarded = studies / "mac16-guarded-tools"
    frozen = studies / "mac16-frozen-mma"
    previous = check.load(
        frozen / "attempts/20261219T200338Z-e61636d7/cases.json"
    )
    current = check.load(
        guarded / "attempts/20261219T231729Z-70a53335/cases.json"
    )
    audit = check.load(guarded / "audit.json")
    assert previous["startup"]["id"] != current["startup"]["id"]
    assert previous["metal_sha256"] != current["metal_sha256"]
    for name, count in (("tools", 200), ("negatives", 30)):
        assert len({r["id"] for r in current[name]}) == count
        for old, new in zip(previous[name], current[name], strict=True):
            assert all(
                old[key] == new[key] for key in ("id", "input_sha256", "reason")
            )
    reasons = Counter(row["reason"] for row in current["tools"])
    assert reasons["pass"] == audit["score"]["correct"] == 187
    assert audit["score"]["eligible"] and not audit["cohort_pass"]
    raw = base.raw_failures(current["negatives"])
    assert raw == audit["raw_negative"]
    assert len(raw["unwanted"]) == len(raw["truncated"]) == 5
    overlap = set(raw["unwanted"]) & set(raw["truncated"])
    assert overlap == set(audit["intercepted"]) == {"irrelevance_111"}
    assert (
        sum(
            check.single.negative.verdict(row) == "abstained"
            for row in current["negatives"]
        )
        == 21
    )
