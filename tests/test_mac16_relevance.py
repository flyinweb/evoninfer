"""Reject altered request order, response budgets and tool-bearing reviews."""

import copy
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import screen_compact_relevance as compact

    monkeypatch.setattr(compact.base, "decision", compact.decision)
    return compact


def example():
    return dict(
        model="local",
        user="demo",
        max_tokens=160,
        messages=[dict(role="user", content="Read the ticket.")],
        tools=[dict(type="function", function=dict(name="read_ticket"))],
    )


def review(text='{"decision":"CALL","explanation":"match"}'):
    return dict(
        message=dict(role="assistant", content=text),
        finish="stop",
        tokens=14,
        wall_s=0.34,
    )


def test_capability_probe_is_inert_and_charged(probe):
    body = example()
    stage = probe.decision(body)
    assert not {"tools", "tool_choice", "functions"}.intersection(stage)
    assert stage["max_tokens"] == 64
    request, reply = probe.base.next_step(body, review())
    assert reply is None
    assert request == dict(body, max_tokens=146)
    request, reply = probe.base.next_step(
        body, review('{"decision":"ABSTAIN","explanation":"Unavailable."}')
    )
    assert request is None
    assert reply["message"]["content"] == "Unavailable."


@pytest.mark.parametrize(
    "bad",
    [
        dict(finish="length"),
        dict(tokens=160),
        dict(
            message=dict(
                content='{"decision":"ABSTAIN","decision":"CALL","explanation":"match"}'
            )
        ),
        dict(
            message=dict(
                content='{"decision":"CALL","explanation":"<tool_call>"}'
            )
        ),
        dict(message=dict(content='{"decision":"MAYBE","explanation":"?"}')),
        dict(message=dict(review()["message"], tool_calls=[{}])),
    ],
)
def test_no_dispatch_after_invalid_review(probe, bad):
    with pytest.raises(ValueError):
        probe.base.next_step(example(), dict(review(), **bad))


def test_review_replay_binds_time_arguments_and_attempts(probe):
    body = example()
    response = review('{"decision":"ABSTAIN","explanation":"Unavailable."}')
    response["input_sha256"] = probe.base.fingerprint(probe.decision(body))
    row = dict(scoped=True, calls=[response])
    assert probe.base.replay(row, body)["finish"] == "stop"
    for changes in (
        dict(tokens=65),
        dict(wall_s=float("nan")),
        dict(input_sha256="0" * 64),
    ):
        with pytest.raises(ValueError):
            probe.base.replay(
                dict(row, calls=[dict(response, **changes)]), body
            )
    with pytest.raises(ValueError):
        probe.base.replay(dict(row, calls=[response, response]), body)


def test_replay_both_paired_studies(probe, monkeypatch):
    base = probe.base
    if not all(
        (probe.paired.bfcl.ROOT / key).is_file() for key in probe.paired.SOURCES
    ):
        pytest.skip("Full replay requires the locked BFCL files")
    past = set()
    for name, runner in [
        ("mac16-relevance", base),
        ("mac16-compact-relevance", probe),
    ]:
        d = ROOT / "docs/performance/experiments" / name
        (file,) = d.glob("attempts/*/cases.json")
        rows = json.loads(file.read_text())["rows"]
        keys = {row["id"] for row in rows}
        assert not past.intersection(keys)
        past.update(keys)
        if runner is base:
            monkeypatch.setattr(base, "decision", probe.review_request)
        else:
            monkeypatch.setattr(base, "decision", probe.decision)
            monkeypatch.setattr(base, "fixtures", probe.fixtures)
        assert base.compare(rows) == json.loads((d / "audit.json").read_text())
        corrupted = copy.deepcopy(rows)
        corrupted[1]["reason"] = "changed"
        with pytest.raises(ValueError):
            base.compare(corrupted)
