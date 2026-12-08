"""Regression checks for the standalone evaluation tools."""

import json
import sys
import urllib.request
from pathlib import Path

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    yield
    for name in ("bfcl_holdout", "recurrent_agent"):
        sys.modules.pop(name, None)


def test_verification_policy_is_local_to_its_requested_turn(scripts):
    from recurrent_agent import VerificationPolicy

    policy = VerificationPolicy(width=24, warmup=2, first_tool_cap=4)

    def options(roles):
        req = urllib.request.Request(
            "http://localhost/",
            data=json.dumps(
                {"messages": [{"role": role} for role in roles]}
            ).encode(),
        )
        return json.loads(policy.http_request(req).data).get(
            "nanoattention_options"
        )

    assert options(["user"]) is None
    assert options(["user", "assistant", "tool"]) == {"verify_cap": 4}
    assert options(["user", "tool", "user"]) is None
    assert options(["user", "tool", "user", "tool"]) is None
    assert options(["user", "tool", "user", "tool", "user"]) == {
        "hint_width": 24
    }


def test_bfcl_keeps_literal_values_and_rejects_unknown_arguments(scripts):
    from bfcl_holdout import expressions_for, schema

    batch = [
        ("a", "lookup", {"name": "O'Reilly"}),
        ("b", "lookup", {"other": "value"}),
        ("c", "undeclared", {}),
    ]
    expressions, positions, observations = expressions_for(
        batch, {"lookup": {"name"}}
    )
    assert expressions == ['lookup(name="O\'Reilly")']
    assert positions == [0]
    assert len(observations) == len(batch)
    assert schema(
        {"type": "list", "items": {"type": "bool"}},
        {"list": "array", "bool": "boolean"},
    ) == {"type": "array", "items": {"type": "boolean"}}
