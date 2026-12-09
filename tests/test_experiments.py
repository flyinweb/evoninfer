"""Regression checks for the standalone evaluation tools."""

import json
import sys
import urllib.request
from pathlib import Path

import pytest

from evoninfer import benchmark
from evoninfer.client import Client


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


@pytest.mark.parametrize("mode", [None, 0, 1, 2])
def test_expert_mode_is_sent_on_both_turns(scripts, mode):
    from recurrent_agent import VerificationPolicy

    body = []

    class Capture(urllib.request.BaseHandler):
        def default_open(self, request):
            body.append(json.loads(request.data))
            raise InterruptedError("Captured before network access")

    client = Client("http://localhost/v1", "test", "ticket", moe_mode=mode)
    client.http.add_handler(VerificationPolicy(0, 1, 4))
    client.http.add_handler(Capture())
    for roles in (["user"], ["user", "assistant", "tool"]):
        with pytest.raises(InterruptedError, match="Captured"):
            client.turn([{"role": role} for role in roles])
    options = {} if mode is None else {"moe_mode": mode}
    assert body[0].get("nanoattention_options", {}) == options
    assert body[1]["nanoattention_options"] == {**options, "verify_cap": 4}


def test_matched_expert_modes_use_separate_cache_scopes(monkeypatch):
    def job(url, key, seed, index, lines, scope, mode):
        return dict(scope=scope, mode=mode, passed=True, wall_s=1, requests=[])

    monkeypatch.setattr(benchmark, "_job", job)
    scopes = []
    for mode in (0, 1):
        result = benchmark.measure("", "", 7, 4, 2, 0, moe_mode=mode)
        (scope,) = {case["scope"] for case in result["cases"]}
        assert {case["mode"] for case in result["cases"]} == {mode}
        scopes.append(scope)
    assert scopes[0] != scopes[1]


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
