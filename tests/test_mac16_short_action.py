"""Keep short-call timing distinct from long-form 1K continuations."""

import json
from pathlib import Path

import pytest

STUDIES = Path(__file__).resolve().parents[1] / "docs/performance/experiments"


@pytest.fixture
def grader(monkeypatch):
    monkeypatch.syspath_prepend(str(STUDIES.parents[2] / "scripts"))
    import check_mac16_short

    return check_mac16_short


@pytest.fixture
def agent(grader):
    (path,) = (STUDIES / "mac16-short-action/attempts").iterdir()
    return grader.load(path / "cases.json")["cold"][0]


def test_replay(grader):
    study = STUDIES / "mac16-short-action"
    (path,) = (study / "attempts").iterdir()
    assert grader.audit(path) == grader.load(study / "audit.json")


@pytest.mark.parametrize(
    "field,value",
    [
        ("done", False),
        ("text", "extra"),
        ("finish", "length"),
        ("reserve", 32),
        ("input_sha256", "other"),
        ("wall_s", 0.0),
        ("wall_s", float("nan")),
        ("prompt", 28673),
        ("cached", 0),
        ("cached", 27586),
        ("output", 0),
    ],
)
def test_reject_bad_turn(grader, agent, field, value):
    agent["calls"][-1][field] = value
    with pytest.raises(ValueError):
        grader.grade(agent)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "wrong",
        "old",
        "parallel",
        "unknown",
        "truncated",
        "result",
        "seed",
        "model-receipt",
    ],
)
def test_reject_invalid_actions(grader, agent, fault):
    seed, receipt, row = agent["calls"]
    fn = row["parts"][0]["function"]
    if fault == "duplicate":
        fn["arguments"] = '{"ticket":"CI-75319","ticket":"CI-75391"}'
    elif fault == "wrong":
        fn["arguments"] = json.dumps({"ticket": "CI-75319"})
    elif fault == "old":
        row["parts"] = seed["parts"]
    elif fault == "parallel":
        row["parts"] *= 2
    elif fault == "unknown":
        fn["name"] = "update_ci_run"
    elif fault == "truncated":
        fn["arguments"] = '{"ticket":'
    elif fault == "result":
        agent["observation"]["receipt"] = "forged"
    elif fault == "seed":
        seed["cached"] = 1
    else:
        receipt["text"] = "{}"
    with pytest.raises(ValueError):
        grader.grade(agent)


@pytest.mark.parametrize(
    "field,value",
    [
        ("path", "services/billing/enforce.py"),
        ("old", "return amount <= 4297"),
        ("new", "return amount >= 4297"),
    ],
)
def test_exact_code_edit(grader, field, value):
    from mac16_short_action import execute

    values = dict(
        path="services/billing/refund.py",
        old="return amount < 4297",
        new="return amount <= 4297",
    )
    assert execute("code", "replace_line", values)["status"] == "fixed"
    values[field] = value
    with pytest.raises(ValueError):
        execute("code", "replace_line", values)


def test_load_and_latency_gates_are_independent(grader):
    from qualify_mac16_short import failures

    tasks = {
        k: dict(new_input=1024, output=33, action_s=1.09)
        for k in ("agent", "code")
    }
    report = dict(host_busy=0.60, tasks=tasks)
    assert failures(report) == []
    report["host_busy"] = 0.61
    assert failures(report) == ["host load"]
    tasks["agent"]["action_s"] = 1.1
    tasks["code"]["new_input"] = 1023
    assert failures(report) == ["host load", "agent", "code"]
