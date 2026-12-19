"""Protect fixture identity and the AX-02/09 replay gates without model loads."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def session(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_session

    return measure_mac16_session


@pytest.mark.parametrize(
    "kind,old,new",
    [("agent", "CI-84271", "CI-94217"), ("code", "9184", "8371")],
)
def test_phase_dependencies(session, kind, old, new):
    tasks = {p: session.fixture(kind, p) for p in session.PHASES}
    assert tasks["seed"] == tasks["repeat"]
    assert tasks["restore"] == tasks["fork"] == tasks["evicted"]
    seed, fork, changed = (tasks[p][0] for p in ("seed", "fork", "changed"))
    assert seed[0] == fork[0] != changed[0]
    assert old not in seed[0]["content"] and new not in seed[0]["content"]
    assert fork[1] == changed[1]
    assert seed[1]["content"].count(old) == 1
    assert seed[1]["content"].replace(old, new) == fork[1]["content"]


def example(session, kind, phase):
    initial = phase in ("seed", "repeat")
    miss = phase in ("seed", "changed", "evicted")
    hit = phase == "restore"
    if kind == "code":
        size = "9184" if initial else "8371"
        name = "replace_line"
        args = dict(
            path="services/billing/enforce.py",
            old="return amount > " + size,
            new="return amount >= " + size,
        )
    else:
        name = "read_ci_run"
        args = dict(ticket="CI-84271" if initial else "CI-94217")
    outcome = session.grader(phase)(kind, name, args)
    body = session.payload(kind, *session.fixture(kind, phase))
    base = dict(
        wall_s=1,
        output=10,
        first_visible_s=0.5,
        prompt=28000,
        cached=0 if miss else 10000,
        reserve=4096,
        done=True,
    )
    return dict(
        kind=kind,
        phase=phase,
        passed=True,
        calls=[
            dict(
                **base,
                step="action",
                finish="tool_calls",
                input_sha256=session.cases.fingerprint(body),
                tool=name,
                arguments=args,
            ),
            dict(
                **base,
                step="receipt",
                finish="stop",
                answer=json.dumps(outcome),
            ),
            dict(
                **base, step="recall", finish="stop", answer=outcome["receipt"]
            ),
        ],
        disk=dict(
            reads=int(hit),
            read_bytes=int(hit) * 333,
            writes=int(miss),
            write_bytes=int(miss) * 333,
            failures=0,
        ),
        stage=dict(samples=3, wall_s=0.1, before=3, peak=5, after=4),
        evicted=dict(entries=2),
    )


def test_replay_requires_real_disk_hit_and_matching_operation(session):
    rows = [
        example(session, k, p)
        for k in session.cases.KINDS
        for p in session.PHASES
    ]
    assert session.compare(rows)["code"]["continuous"] == 10
    for phase, container, key, value in [
        ("fork", "action", "arguments", dict(ticket="CI-84271")),
        ("restore", "disk", "reads", 0),
        ("restore", "stage", "peak", (12 << 30) + 1),
        ("changed", "action", "cached", 99),
        ("evicted", "evicted", "entries", 0),
        ("repeat", "action", "input_sha256", "changed"),
    ]:
        row = rows[session.PHASES.index(phase)]
        record = row["calls"][0] if container == "action" else row[container]
        old = record[key]
        record[key] = value
        with pytest.raises(ValueError):
            session.compare(rows)
        record[key] = old
