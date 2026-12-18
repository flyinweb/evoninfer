"""Adaptive speculation stays bounded and local to a resident conversation."""

from unittest.mock import Mock

import pytest

from evoninfer import memory
from evoninfer.engine.draft_policy import DraftPolicy
from evoninfer.engine.sessions import ConversationPool


def observation(**overrides):
    return (
        dict(
            speculative_accepted=4,
            speculative_proposed=40,
            verify_gpu_seconds=0.6,
            decode_seconds=1.0,
        )
        | overrides
    )


@pytest.mark.parametrize(
    "change",
    [
        {"speculative_accepted": 10},
        {"verify_gpu_seconds": 0.49},
        {"decode_seconds": 0},
        {"speculative_proposed": 31},
        {"native_attempts": 2},
    ],
)
def test_no_backoff_for_good_or_insufficient_evidence(change):
    policy = DraftPolicy()
    for _ in range(3):
        policy.observe("adaptive", observation(**change))
    assert not policy.cooldown


def test_memory_pressure_does_not_modify_the_original_request(monkeypatch):
    policy = DraftPolicy()
    plan = dict(decode_options=dict(route_probe=True))
    monkeypatch.setattr(memory, "pressure", lambda: 2)
    trimmed, reason = policy.select(plan)
    assert reason == "memory-pressure"
    assert trimmed["decode_options"] == {"route_probe": True, "verify_cap": 1}
    assert plan["decode_options"] == {"route_probe": True}
    for key in ("verify_cap", "hint_width", "lookup_width"):
        override = dict(decode_options={key: 4})
        assert policy.select(override) == (override, "explicit-or-tool")
    monkeypatch.setattr(memory, "pressure", lambda: 1)
    assert policy.select(plan) == (plan, "adaptive")


def test_backoff_recovery_and_slot_isolation(monkeypatch):
    monkeypatch.setattr(memory, "pressure", lambda: 1)
    slot = Mock(context=32768, worker_starts=1, metrics=[{}], records=[])
    slot.prepare.side_effect = lambda payload: dict(
        tools=payload.get("tools"), decode_options={}
    )
    slot.execute.side_effect = lambda plan: dict(
        choices=[dict(message={})], nanoattention=observation()
    )
    pool = ConversationPool(lambda: slot, 1)
    pool.adaptive_draft = True

    def run(user="first", tools=False):
        request = pool.prepare(
            dict(
                user=user,
                messages=[dict(role="user", content="hello")],
                tools=tools,
            )
        )
        data = pool.execute(request)["nanoattention"]
        return data["draft_policy"], slot.execute.call_args.args[0][
            "decode_options"
        ]

    assert run() == run() == ("adaptive", {})
    assert run(tools=True) == ("adaptive", {})
    assert run() == run() == ("low-acceptance", {"verify_cap": 1})
    assert run() == run() == ("adaptive", {})
    assert run("second") == ("adaptive", {})
    assert run("first") == ("adaptive", {})


@pytest.mark.parametrize(
    "value", ["memory-pressure", "low-acceptance", "private text"]
)
def test_trace_keeps_only_known_draft_decisions(value):
    from evoninfer.telemetry import Measurement

    measurement = Measurement("/v1/chat/completions")
    measurement.attach(
        dict(
            nanoattention={"draft_policy": value},
            choices=[{"finish_reason": "stop"}],
        )
    )
    assert measurement.data.get("draft_policy") == (
        None if value == "private text" else value
    )
