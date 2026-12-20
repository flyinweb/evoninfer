"""Check that a shadow selector can never improve a raw grade by blocking it."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_operation_choice

    return screen_operation_choice


def response(study, body, text):
    return dict(
        input_sha256=study.fingerprint(body),
        finish="stop",
        wall_s=0.25,
        message=dict(role="assistant", content=text),
    )


def synthetic(study):
    rows = []
    for key, expected, body in study.fixtures():
        fn = body["tools"][0]["function"]
        selector = response(study, study.selection(body), "NO")
        raw = response(study, body, "")
        raw["finish"] = "tool_calls"
        args = dict(
            resource_id=next(iter(expected.values()))["resource_id"][0]
            if expected
            else "other"
        )
        raw["message"]["tool_calls"] = [
            dict(
                type="function",
                id="call",
                function=dict(name=fn["name"], arguments=json.dumps(args)),
            )
        ]
        rows.append(
            dict(
                id=key,
                raw=raw,
                selector=selector,
                choice="NO",
                reason="pass" if expected else "unexpected-call",
            )
        )
    return rows


def test_only_user_question_and_output_are_supplied(study):
    fixtures = list(study.fixtures())
    assert len(fixtures) == 40
    for key, expected, body in fixtures:
        request = study.selection(body)
        assert "tools" not in request
        assert request["max_tokens"] == 12 and body["max_tokens"] == 512
        assert json.loads(request["messages"][1]["content"]) == dict(
            output=body["tools"][0]["function"]["description"],
            request=body["messages"][-1]["content"],
        )
        assert bool(expected) == key.endswith("/use")


@pytest.mark.parametrize(
    "text,finish",
    [
        ("YES because", "stop"),
        ("NO", "length"),
        ("", "stop"),
        ("yes", "stop"),
        (" NO ", "tool_calls"),
    ],
)
def test_invalid_decisions_are_never_abstentions(study, text, finish):
    row = response(study, {}, text)
    row["finish"] = finish
    assert study.decision(row) == "invalid"


def test_shadow_routing_cannot_rewrite_grade(study):
    rows = synthetic(study)
    report = study.compare(rows)
    for group in report["groups"].values():
        assert group["routing"]["would_block_unwanted"] == 10
        assert group["routing"]["correct_call_at_risk"] == 10
        assert group["skip"] == {"unexpected-call": 10}
        assert group["use"] == {"pass": 10}
    assert report["timing_s"]["selector"]["total"] == 10
    with pytest.raises(ValueError):
        study.compare(rows[:-1])
    rows[0]["choice"] = "YES"
    with pytest.raises(ValueError, match="decision"):
        study.compare(rows)


def test_invalid_negative_is_unresolved(study):
    rows = synthetic(study)
    row = next(x for x in rows if x["id"].endswith("/skip"))
    row["selector"]["finish"] = "length"
    row["choice"] = "invalid"
    route = study.compare(rows)["groups"][row["id"][:2]]["routing"]
    assert route["selector_truncated"] == route["unresolved_unwanted"] == 1
    assert route["would_block_unwanted"] == 9
    row["raw"]["wall_s"] = float("nan")
    with pytest.raises(ValueError, match="time"):
        study.compare(rows)


def test_resource_binding_uses_question_only(study):
    import screen_bound_operation as bound

    seen = set()
    for _key, _, body in study.fixtures():
        before = study.fingerprint(body)
        proposal = bound.selection(body)
        assert study.fingerprint(body) == before
        assert study.selection(body)["messages"][0] == proposal["messages"][0]
        assert "tools" not in proposal
        info = json.loads(proposal["messages"][-1]["content"])
        resource = info["output"]["resource_id"]
        assert resource in info["request"] == body["messages"][-1]["content"]
        assert (
            info["output"]["returned_field"]
            in body["tools"][0]["function"]["description"]
        )
        seen.add(study.fingerprint(proposal))
    assert len(seen) == 40
    for question in ("No resource", "job-20 and job-21"):
        body["messages"][-1]["content"] = question
        with pytest.raises(ValueError, match="Ambiguous"):
            bound.selection(body)


def test_bound_replay_uses_frozen_calls(study):
    import screen_bound_operation as bound

    control = synthetic(study)
    rows = []
    for key, _, body in study.fixtures():
        rows.append(
            dict(
                id=key,
                selector=response(study, bound.selection(body), "YES"),
                choice="YES",
            )
        )
    report = bound.compare(rows, control)
    assert len(report["recovered"]) == len(report["regressed"]) == 20
    assert report["groups"]["en"]["routing"]["would_pass_unwanted"] == 10
    assert report["groups"]["zh"]["skip"] == {"unexpected-call": 10}
    assert "raw" not in rows[0]
    with pytest.raises(ValueError):
        bound.compare(rows[:-1], control)
    rows[0]["raw"] = control[0]["raw"]
    with pytest.raises(ValueError, match="pair"):
        bound.compare(rows, control)


def test_direction_holdout_is_disjoint_and_balanced(study):
    import screen_direction_holdout as trial

    operations = trial.load(trial.CASES)
    old = trial.load(study.CASES)
    items = list(trial.fixtures())
    assert len(items) == 40
    for lang in ("en", "zh"):
        for kind in ("use", "skip"):
            orders = [
                order[0]
                for key, _, _, order in items
                if key.startswith(lang) and key.endswith(kind)
            ]
            assert orders.count("generic") == orders.count("bound") == 5
    for field in ("name", "id", "output"):
        overlapping = [
            dict(operations[0], **{field: old[0][field]}),
            *operations[1:],
        ]
        with pytest.raises(ValueError, match="Reused"):
            trial.disjoint(overlapping, old)


def test_both_classifiers_share_one_first_response(study, monkeypatch):
    import screen_direction_holdout as trial

    with monkeypatch.context() as context:
        context.setattr(study, "CASES", trial.CASES)
        raw = synthetic(study)
    rows = []
    for item, (key, expected, body, order) in zip(
        raw, trial.fixtures(), strict=True
    ):
        rows.append(
            dict(
                id=key,
                order=[*order, "raw"],
                generic=item["selector"],
                bound=response(
                    study,
                    trial.bound.selection(body),
                    "YES" if expected else "NO",
                ),
                raw=item["raw"],
                reason=item["reason"],
            )
        )
    report = trial.compare(rows)
    assert len(report["recovered"]) == 20 and report["regressed"] == []
    assert report["raw_s"]["total"] == 10
    for arm in report["arms"].values():
        assert arm["groups"]["zh"]["skip"] == {"unexpected-call": 10}
    rows[0]["order"].reverse()
    with pytest.raises(ValueError, match="order"):
        trial.compare(rows)
    rows[0]["order"].reverse()
    rows[0]["bound"] = rows[0]["generic"]
    with pytest.raises(ValueError, match="input"):
        trial.compare(rows)
