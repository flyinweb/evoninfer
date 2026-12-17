"""The latest observation must win even when the prompt is identical."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_32k_fresh_result as probe

    return probe


def test_new_ticket_and_unique_results(fresh):
    messages, _ = fresh.changed_fixture("agent")
    text = messages[1]["content"]
    assert fresh.TICKET in text and "CI-94217" not in text
    with pytest.raises(ValueError):
        fresh.result(0)("agent", "read_ci_run", {"ticket": "CI-94217"})
    receipts = [
        fresh.result(i)("agent", "read_ci_run", {"ticket": fresh.TICKET})[
            "receipt"
        ]
        for i in range(3)
    ]
    assert len(set(receipts)) == 3


def test_old_receipt_is_never_accepted_after_restore(fresh):
    args = {"ticket": fresh.TICKET}
    value = fresh.result(1)("agent", "read_ci_run", args)
    first = dict(
        step="action",
        tool="read_ci_run",
        arguments=args,
        finish="tool_calls",
        input_sha256=fresh.fingerprint(
            fresh.payload("agent", *fresh.changed_fixture("agent"))
        ),
    )
    reply = dict(step="receipt", answer=json.dumps(value), finish="stop")
    recall = dict(step="recall", answer=value["receipt"], finish="stop")
    case = dict(kind="agent", calls=[first, reply, recall], passed=True)
    for row in case["calls"]:
        row.update(
            reserve=4096,
            prompt=27704,
            output=12,
            cached=26624,
            done=True,
            wall_s=1,
            first_visible_s=0.5,
        )
    fresh.validate(case, 1)
    with pytest.raises(ValueError, match="incorrect receipt"):
        fresh.validate(case, 2)
    recall["answer"] = fresh.result(0)("agent", "read_ci_run", args)["receipt"]
    with pytest.raises(ValueError, match="incorrect receipt"):
        fresh.validate(case, 1)
