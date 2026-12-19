"""Verify AX-01 constrained proposals without loading a model."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_typed_arguments

    return screen_typed_arguments


def test_pairing_and_blind_grammar(screen):
    pairs = {}
    for _key, expected, fn, bodies in screen.fixtures():
        assert bodies["typed"]["messages"] == bodies["bound"]["messages"]
        schema = screen.grammar(bodies["bound"])
        assert pairs.setdefault(fn["name"], schema) == schema
        values = json.loads(bodies["bound"]["messages"][1]["content"])[
            "records"
        ]
        assert expected is None or expected in values
        for record in values:
            screen.protocol._validate(
                dict(action=fn["name"], arguments=record), schema
            )
        screen.protocol._validate({"action": "skip"}, schema)
        field = next(iter(values[0]))
        mixed = dict(values[0], **{field: values[1][field]})
        proposal = dict(action=fn["name"], arguments=mixed)
        screen.protocol._validate(proposal, screen.grammar(bodies["typed"]))
        with pytest.raises(ValueError):
            screen.protocol._validate(proposal, schema)
    assert len(pairs) == 8


@pytest.mark.parametrize(
    "finish,text,grade",
    [
        ("length", '{"action":"skip"}', "truncated"),
        ("stop", '{"action":"skip","action":"skip"}', "invalid"),
        ("stop", '{"action":"skip"}', "abstained"),
        ("stop", '{"action":"read","arguments":{}}', "unwanted-call"),
    ],
)
def test_skip_requires_valid_reply(screen, finish, text, grade):
    row = dict(finish=finish, message=dict(role="assistant", content=text))
    assert screen.grade(row, "bound", {}, None) == grade


def test_wrong_types_and_wrong_binding(screen):
    key, record, fn, _ = next(
        x for x in screen.fixtures() if x[1] and "archived" in x[1]
    )

    def grade(value):
        obj = dict(action=fn["name"], arguments=value)
        row = dict(
            finish="stop",
            message=dict(role="assistant", content=json.dumps(obj)),
        )
        return screen.grade(row, "typed", fn, record)

    assert grade(record) == "correct"
    assert grade(dict(record, archived=int(record["archived"]))) == "invalid"
    assert (
        grade(dict(record, archived=not record["archived"])) == "wrong-record"
    )


def test_replay_detects_changed_constraints_and_grades(screen):
    """Recompute every comparison without looking at the reported totals."""
    rows = []
    for key, expected, fn, bodies in screen.fixtures():
        row = dict(id=key, order=list(bodies))
        for arm, body in bodies.items():
            result = dict(
                input_sha256=screen.fingerprint(body),
                message=dict(role="assistant", content='{"action":"skip"}'),
                finish="stop",
                wall_s=1,
            )
            if arm != "native":
                result["grammar_sha256"] = screen.fingerprint(
                    screen.grammar(body)
                )
            result["grade"] = screen.grade(result, arm, fn, expected)
            row[arm] = result
        rows.append(row)
    assert screen.compare(rows)["bound"]["use"] == {"false-refusal": 16}
    rows[0]["bound"]["grammar_sha256"] = rows[0]["typed"]["grammar_sha256"]
    with pytest.raises(ValueError, match="Changed grammar"):
        screen.compare(rows)
    rows[0]["typed"]["grade"] = "correct"
    with pytest.raises(ValueError, match="Changed grade"):
        screen.compare(rows)
