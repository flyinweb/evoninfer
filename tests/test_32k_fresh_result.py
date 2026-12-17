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


def test_reviewed_changes_after_long_restores(fresh):
    from perf_journal import ROOT, STUDIES, load, read_receipt, sha

    directory = ROOT / STUDIES / "qwen-32k-fresh-result"
    attempt = directory / "attempts/20261217T172113Z-3d12d4a4"
    plan = directory / "plan.json"
    status, digest = read_receipt(attempt, load(plan), sha(plan))
    receipt = load(attempt / "receipt.json")
    assert status == "complete" and digest == sha(attempt / "cases.json")
    assert load(directory / "review.json")["attempts"][attempt.name] == sha(
        attempt / "receipt.json"
    )
    for key, path in load(plan)["inputs"].items():
        if path.startswith("scripts/"):
            assert receipt["inputs_sha256"][key] == sha(ROOT / path)
    data = load(attempt / "cases.json")
    assert data["host"] == receipt["hardware"]
    assert data["host"]["ram_bytes"] == 96 << 30
    assert [arm["tier"] for arm in data["arms"]] == [64, 96]
    for arm in data["arms"]:
        assert "error" not in arm
        assert arm["simulated_ram"] is (arm["tier"] == 64)
        active = arm["startup"]["active"]
        assert arm["startup"]["status"] == "pass"
        assert active["dflash"] and active["adaptive_draft"]
        assert active["context"] == 32768 and active["max_tokens"] == 4096
        assert active["slots"] == 1 and active["weights"] == "MLX Q4"
        limit = (arm["tier"] * 3 // 4) << 30
        assert not arm["guard"]["blocked"]
        assert (
            0
            < arm["guard"]["peak_bytes"]
            <= arm["guard"]["limit_bytes"]
            == limit
        )
        assert [c["state"] for c in arm["cases"]] == list(fresh.STATES)
        for index, case in enumerate(arm["cases"]):
            fresh.validate(case, index)
