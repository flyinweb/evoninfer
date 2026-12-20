"""Offline checks must not turn abstentions or flags into successful calls."""

from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import tool_preflight

    return tool_preflight


@pytest.fixture
def body():
    parameters = dict(
        type="object",
        properties=dict(
            x=dict(type="number"), optional=dict(type="integer", default=5)
        ),
        required=["x"],
    )
    return dict(
        messages=[
            dict(role="system", content="Use 7"),
            dict(role="user", content="Use -3, 21 and 2.50."),
        ],
        tools=[
            dict(
                type="function",
                function=dict(name="sample", parameters=parameters),
            )
        ],
    )


def call(args, ident="a", name="sample"):
    return dict(
        type="function", id=ident, function=dict(name=name, arguments=args)
    )


@pytest.mark.parametrize(
    "args,expected",
    [
        ('{"x":-3,"optional":5}', "unflagged"),
        ('{"x":2.5}', "unflagged"),
        ('{"x":7}', "review"),
        ('{"x":3}', "review"),
        ('{"x":1}', "review"),
        ('{"x":true}', "block"),
        ('{"x":1,"x":2}', "block"),
        ('{"x":NaN}', "block"),
        ('{"x":1e500}', "block"),
        ("{}", "block"),
        ("[]", "block"),
        ("{", "block"),
    ],
)
def test_numeric_evidence(audit, body, args, expected):
    assert audit.preflight(body, [call(args)], {"sample"}) == expected


def test_grants_and_batch_integrity(audit, body):
    good = call('{"x":21}')
    review = call('{"x":42}', ident="b")
    unknown = call('{"x":21}', ident="c", name="other")
    assert audit.preflight(body, [], set()) == "no-call"
    assert audit.preflight(body, [good], set()) == "block"
    assert audit.preflight(body, [good, good], {"sample"}) == "block"
    assert (
        audit.preflight(body, [review, unknown], {"sample", "other"}) == "block"
    )
    assert audit.preflight(body, [review, good], {"sample"}) == "review"


def test_bfcl_annotation_is_not_a_parameter_name(audit, body):
    parameters = body["tools"][0]["function"]["parameters"]
    parameters["optional"] = ["optional"]
    args = [call('{"x":21,"optional":true}')]
    assert audit.preflight(body, args, {"sample"}, adapt=True) == "block"
    assert "optional" in parameters
    assert (
        audit.preflight(body, [call('{"x":21}')], {"sample"}, adapt=True)
        == "unflagged"
    )
