"""AX-09/05. Replay saturated admission and idle pressure recovery offline."""

from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_guarded_pressure as gate

    attempt = (
        gate.ROOT
        / "docs/performance/experiments/mac16-guarded-pressure/attempts/20261220T010811Z-82673857"
    )
    return gate, attempt


def test_guarded_pressure_record(replay):
    gate, attempt = replay
    result = gate.audit(attempt)
    assert result == gate.load(attempt.parents[1] / "audit.json")
    assert result["pressure_simulated"] and not result["product_qualified"]


@pytest.mark.parametrize(
    "index,key,value",
    [
        (1, "status", 200),
        (
            15,
            "wire",
            '{"error":{"code":"memory_budget","type":"server_error"}}',
        ),
        (16, "retry_after", None),
        (
            17,
            "wire",
            '{"error":{"code":"memory_pressure","type":"server_error"}}',
        ),
        (18, "input_sha256", "0" * 64),
        (19, "wire", "data: [DONE]\n\n"),
    ],
)
def test_changed_response_fails(replay, index, key, value):
    gate, attempt = replay
    data = gate.load(attempt / "cases.json")
    data["requests"][str(index)][key] = value
    with pytest.raises(ValueError):
        gate.grade(data)


@pytest.mark.parametrize(
    "fault",
    [
        "replay",
        "serial",
        "leaked",
        "duplicate",
        "too_early",
        "pressure",
        "reserve",
        "limit",
        "blocked",
        "partial",
    ],
)
def test_all_three_executions_must_be_accounted_for(replay, fault):
    gate, attempt = replay
    data = gate.load(attempt / "cases.json")
    events = data["events"]
    if fault == "replay":
        events.append(dict(event="execute", starts=2))
    elif fault == "serial":
        next(e for e in events if e["event"] == "cold")["pending"] = 1
    elif fault == "leaked":
        events[-1]["outstanding"] = 1
    elif fault == "duplicate":
        data["restored"]["starts"] = 3
    elif fault == "too_early":
        data["denied"]["live"] = True
    elif fault == "pressure":
        data["unloaded"]["guard"]["last_unload"] = "idle_timeout"
    elif fault == "reserve":
        data["denied"]["guard"]["last_budget_check"]["startup_bytes"] = 0
    elif fault == "limit":
        data["restored"]["guard"]["peak_bytes"] = (12 << 30) + 1
    elif fault == "blocked":
        data["initial"]["guard"]["blocked"] = True
    else:
        del data["requests"]["3"]
    with pytest.raises(ValueError):
        gate.grade(data)
