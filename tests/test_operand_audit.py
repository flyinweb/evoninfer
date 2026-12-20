"""Separate evidence availability from semantic validity and tool permission."""

from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import audit_mma_operands

    return audit_mma_operands


@pytest.mark.parametrize(
    "value,text,ok",
    [
        (2, "12", False),
        (2, "-2", False),
        (2, "2.7", False),
        (123, "4,123", False),
        (-2.5, "move -2.5 units", True),
        ("en", "french", False),
        (True, "1", False),
        (False, "FALSE", True),
        (None, "null", False),
        ({"a": ["Café", 3]}, "CAFÉ 3", True),
        ({"a": ["Café", 4]}, "CAFÉ 3", False),
        ({}, "", False),
        ([], "", False),
    ],
)
def test_scalar_and_nested_evidence(audit, value, text, ok):
    assert audit.literal(value, text) is ok


def test_description_and_defaults_are_not_user_evidence(audit):
    tool = dict(name="find", parameters=dict(required=["city", "limit"]))
    body = dict(
        messages=[
            dict(role="system", content="Paris 4"),
            dict(role="user", content="Paris"),
        ],
        tools=[dict(function=tool)],
    )
    call = dict(
        function=dict(name="find", arguments='{"city":"Paris","limit":4}')
    )
    assert audit.missing(body, [call]) == ["limit"]
    call["function"]["arguments"] = '{"city":"Paris","limit":4,"limit":3}'
    with pytest.raises(ValueError):
        audit.missing(body, [call])
