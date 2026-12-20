"""AX-01/05. A diagnostic permit cannot stand in for a correct tool call."""

import json
from pathlib import Path

import pytest

from evoninfer.http import RequestError


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import guarded_applicability

    return guarded_applicability


@pytest.fixture
def body():
    return dict(
        messages=[dict(role="user", content="Is build Z-2 green?")],
        tools=[
            dict(
                type="function",
                function=dict(
                    name="get_status", description="Read build status."
                ),
            )
        ],
        model="local",
        max_tokens=160,
    )


def result(check, body, permit=True):
    return dict(
        input_sha256=check.fingerprint(check.request(body)),
        budget=32,
        finish="stop",
        usage=dict(completion_tokens=10),
        message=dict(
            role="assistant",
            content=json.dumps(dict(exact=permit, supplied=permit)),
        ),
    )


def test_no_executable_catalog_or_ground_truth(check, body):
    req = check.request(dict(body, answer="forbidden", id="sample_77"))
    assert req == check.request(body)
    assert "tools" not in req and req["max_tokens"] == 32
    assert req["response_format"]["json_schema"]["strict"] is True
    assert json.loads(req["messages"][1]["content"]) == dict(
        request=body["messages"][0]["content"],
        catalog=[body["tools"][0]["function"]],
    )


@pytest.mark.parametrize(
    "text",
    [
        '{"exact":1,"supplied":true}',
        '{"exact":true}',
        '{"exact":true,"supplied":"false"}',
        '{"exact":true,"exact":false,"supplied":true}',
        '{"exact":true,"supplied":true,"name":"other"}',
    ],
)
def test_no_json_coercion(check, body, text):
    row = result(check, body)
    row["message"]["content"] = text
    with pytest.raises(RequestError):
        check.decision(check.request(body), row)


def test_missing_operand_and_truncation_are_distinct(check, body):
    row = result(check, body)
    req = check.request(body)
    assert check.decision(req, row) == "permit"
    row["message"]["content"] = '{"exact":true,"supplied":false}'
    assert check.decision(req, row) == "missing"
    assert check.decision(req, dict(row, finish="length")) == "truncated"
    assert check.decision(req, dict(row, error="failed")) == "error"
    with pytest.raises(ValueError):
        check.decision(req, dict(row, input_sha256="0" * 64))
    row["message"]["tool_calls"] = [dict(type="function")]
    with pytest.raises(RequestError):
        check.decision(req, row)


@pytest.fixture
def synthetic(check, body, monkeypatch):
    """Hold the grading boundary constant without downloading the BFCL data in CI."""
    fixtures = []
    rows = []
    for arm, n in (
        ("full", 200),
        ("removed", 200),
        ("simple", 30),
        ("negative", 30),
    ):
        for i in range(n):
            key = str(i)
            fixtures.append((arm, key, body))
            rows.append(
                dict(
                    result(check, body, arm in ("full", "simple")),
                    arm=arm,
                    id=key,
                )
            )
    monkeypatch.setattr(check, "fixtures", lambda: iter(fixtures))
    prior = dict(
        tools=[
            dict(id=str(i), reason="pass" if i < 187 else "failure")
            for i in range(200)
        ],
        negatives=[dict(id="0", reason="unexpected-call")],
    )
    return prior, rows


def test_overlay_never_creates_proposal_credit(check, synthetic):
    prior, rows = synthetic
    report = check.grade(rows, prior)
    assert report["retained_correct"] == 187 and report["screen_pass"]
    assert not report["product_qualified"]
    rows[0]["message"] = rows[200]["message"]
    assert check.grade(rows, prior)["retained_correct"] == 186
    rows[1]["message"] = rows[201]["message"]
    assert not check.grade(rows, prior)["screen_pass"]


@pytest.mark.parametrize("i", [200, 430])
def test_one_false_permit_rejects_candidate(check, synthetic, i):
    prior, rows = synthetic
    rows[i]["message"] = rows[0]["message"]
    report = check.grade(rows, prior)
    assert not report["screen_pass"]
    assert report["surviving_unwanted"] == (["0"] if i == 430 else [])


def test_duplicate_or_missing_pair_fails(check, synthetic):
    prior, rows = synthetic
    with pytest.raises(ValueError):
        check.grade(rows[:-1], prior)
    rows[218] = rows[217]
    with pytest.raises(ValueError):
        check.grade(rows, prior)


@pytest.fixture
def diagnostic(check):
    import check_applicability_scores

    return check_applicability_scores


def scores(p):
    import math

    return dict(
        token=" true" if p >= 0.5 else " false",
        alternatives=[[" true", math.log(p)], [" false", math.log(1 - p)]],
    )


def test_hidden_boolean_mass_is_conservative(diagnostic):
    import math

    row = dict(
        token="true",
        alternatives=[
            [" true", math.log(0.4)],
            ["true", math.log(0.1)],
            [" false", math.log(0.3)],
        ],
    )
    assert diagnostic.bounds(row, True) == pytest.approx((0.49999, 0.70001))
    assert not diagnostic.dominates(
        [(0.6, 0.8), (0.7, 0.8)], [(0.4, 0.65), (0.5, 0.55)]
    )
    assert diagnostic.dominates(
        [(0.6, 0.8), (0.7, 0.8)], [(0.4, 0.59), (0.5, 0.55)]
    )
    with pytest.raises(ValueError):
        diagnostic.bounds(row, False)


@pytest.mark.parametrize(
    "extra",
    [
        ["true", 0.0],
        [" true", -1.0],
        ["false", 0.5],
        ["maybe", -0.5],
        ["false", float("nan")],
    ],
)
def test_invalid_native_mass_is_rejected(diagnostic, extra):
    score = scores(0.6)
    score["alternatives"].append(extra)
    with pytest.raises(ValueError):
        diagnostic.bounds(score, True)


def test_monotone_bound_does_not_count_one_loss_twice(diagnostic, synthetic):
    _, rows = synthetic
    for row in rows:
        weight = 0.99 if row["arm"] in ("full", "simple") else 0.1
        row["scores"] = [scores(weight), scores(weight)]
    for row in rows[:2]:
        row["scores"] = [scores(0.55), scores(0.62)]
    for row in rows[430:432]:
        row["scores"] = [scores(0.8), scores(0.75)]
        row["message"] = rows[0]["message"]
    rows[3]["scores"] = []
    report = diagnostic.compare(
        rows, {str(i) for i in range(187)}, {str(i) for i in range(5)}
    )
    assert report["collisions"]["0"] == report["collisions"]["1"] == ["0", "1"]
    assert report["monotone_ceilings"] == dict(
        all_negatives=185, prior_unwanted=185
    )
    assert report["optimistic_retained_after_monotone_veto"] == 185
    assert report["unscored"] == [["full", "3"]]
    assert not report["qualification"]


def test_score_replay_requires_no_model_or_download(check, diagnostic):
    folder = (
        check.ROOT / "docs/performance/experiments/mac16-guarded-applicability"
    )
    attempt = folder / "attempts/20261220T034024Z-e16fa1ed"
    report = diagnostic.replay(attempt)
    assert report == check.load(folder / "scores.json")
    assert not report["qualification"]
    assert (
        report["monotone_ceilings"]["all_negatives"]
        <= report["monotone_ceilings"]["prior_unwanted"]
        <= 187
    )
    assert (
        report["optimistic_retained_after_monotone_veto"]
        <= report["monotone_ceilings"]["all_negatives"]
    )


def test_all_recorded_judgments_are_independent_and_typed(check, diagnostic):
    folder = (
        check.ROOT / "docs/performance/experiments/mac16-guarded-applicability"
    )
    path = folder / "attempts/20261220T034024Z-e16fa1ed/cases.json"
    rows = check.load(path)["rows"]
    assert len(rows) == len({r["input_sha256"] for r in rows}) == 460
    for row in rows:
        assert row["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert 0 < row["usage"]["completion_tokens"] <= row["budget"] == 32
        assert diagnostic.evidence(row) is not None
    audit = check.load(folder / "audit.json")
    assert not audit["screen_pass"] and not audit["product_qualified"]
    assert audit["retained_correct"] == 175
    assert (
        audit["negative_permits"]
        == audit["surviving_unwanted"]
        == ["irrelevance_239"]
    )
    assert audit["pair_pass"] == 179
    scores = diagnostic.replay(path.parent)
    assert scores["monotone_ceilings"]["prior_unwanted"] == 172
    assert set(audit["lost_correct"]) < set(
        scores["collisions"]["irrelevance_239"]
    )
