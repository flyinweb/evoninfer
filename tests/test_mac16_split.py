"""Keep AX-01/05 operation, grounding, negative and receipt failures distinct."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def split(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_split as study

    with study.fixtures(), study.catalog.fixtures():
        yield study


def frame(step, text, **extra):
    return dict(step=step, text=text, finish="stop", raw_calls=[], **extra)


@pytest.mark.parametrize("kind", ["agent", "code"])
@pytest.mark.parametrize("phase", ["seed", "repeat"])
def test_split_accepts_exact_calls_and_rejects_wrong_values(split, kind, phase):
    original, expected = split.fixture(kind, phase)
    name = split.OPERATIONS[kind]
    names = [t["function"]["name"] for t in original["tools"]]
    assert names.index(name) == int((kind == "code") != (phase == "repeat"))
    step, req = split.start(original, expected, True)
    assert step == "select" and req["tool_choice"] == "none"
    assert split.structured.schema(req)["properties"]["operation"]["enum"] == [
        *names,
        "none",
    ]

    def send(request, call):
        return split.advance(kind, phase, original, expected, request, call)

    def choose(operation):
        return send(req, frame("select", json.dumps(dict(operation=operation))))

    assert choose("none")[2] == "missing_action"
    assert choose(next(k for k in names if k != name))[2] == "wrong_tool"
    step, args, verdict = choose(name)
    assert step == "arguments" and verdict is None
    value = "6859" if phase == "seed" else "3917"
    fields = (
        dict(ticket="CI-3" + value)
        if kind == "agent"
        else dict(
            path="services/billing/enforce.py",
            old="return amount > " + value,
            new="return amount >= " + value,
        )
    )
    assert value not in json.dumps(args["response_format"])
    text = json.dumps(fields)
    assert (
        send(
            args, frame("arguments", text.replace(value, "1234"), selected=name)
        )[2]
        == "wrong_arguments"
    )
    assert (
        send(args, frame("arguments", "{}", selected=name))[2]
        == "invalid_arguments"
    )
    step, receipt, verdict = send(args, frame("arguments", text, selected=name))
    assert step == "receipt" and verdict is None
    assert (
        receipt["messages"][-2]["tool_calls"][0]["function"]["arguments"]
        == text
    )
    assert receipt["tool_choice"] == "none"
    current = json.loads(receipt["messages"][-1]["content"])["current"]
    assert (
        send(
            receipt, frame("receipt", json.dumps(dict(current, status="wrong")))
        )[2]
        == "wrong_value"
    )
    step, recall, verdict = send(receipt, frame("receipt", json.dumps(current)))
    assert step == "recall" and verdict is None
    assert recall["prompt_cache_key"] == original["prompt_cache_key"]
    assert send(recall, frame("recall", current["receipt"]))[2] == "pass"


@pytest.mark.parametrize("kind", ["agent", "code"])
def test_forbidden_selection_never_reaches_argument_generation(split, kind):
    body, expected = split.fixture(kind, "negative")
    req = split.select(body)

    def choose(operation):
        return split.advance(
            kind,
            "negative",
            body,
            expected,
            req,
            frame("select", json.dumps(dict(operation=operation))),
        )

    for operation in split.FIELDS:
        assert choose(operation) == (None, None, "unwanted_selection")
    step, answer, verdict = choose("none")
    assert step == "answer" and verdict is None
    assert (
        split.advance(
            kind,
            "negative",
            body,
            expected,
            answer,
            frame(step, json.dumps(dict(answer=expected))),
        )[2]
        == "pass"
    )
    partial = dict(frame("select", '{"operation":"none"}'), finish="length")
    assert (
        split.advance(kind, "negative", body, expected, req, partial)[2]
        == "truncated"
    )


@pytest.mark.parametrize(
    "text,grade",
    [
        ('{"operation":"read_ci_run","operation":"none"}', "invalid_select"),
        ('{"operation":"undeclared"}', "invalid_select"),
        ('{"operation":"none","args":{}}', "invalid_select"),
        ("<tool_call>read_ci_run</tool_call>", "unwanted_call"),
    ],
)
def test_selector_never_repairs_or_promotes_untrusted_text(split, text, grade):
    original, expected = split.fixture("agent", "negative")
    assert split.advance(
        "agent",
        "negative",
        original,
        expected,
        split.select(original),
        frame("select", text),
    ) == (None, None, grade)


def test_identical_tasks_are_cold_and_receipt_schema_contains_no_values(split):
    keys = set()
    for kind in split.OPERATIONS:
        for phase in ("seed", "repeat", "negative"):
            direct, expected = split.fixture(kind, phase)
            _, original = split.start(direct, expected, False)
            _, candidate = split.start(direct, expected, True)
            assert original == direct and "tool_choice" not in direct
            assert candidate["messages"][-1]["content"].startswith(
                direct["messages"][-1]["content"]
            )
            assert candidate["tools"] == direct["tools"]
            assert all(
                req["max_tokens"] == 4096 for req in (original, candidate)
            )
            keys.add(original["prompt_cache_key"])
    assert len(keys) == 6


def test_literal_presence_does_not_qualify_a_distractor(split):
    import check_mac16_split as check

    body, _ = split.fixture("agent", "seed")

    def locate(ticket):
        return check.evidence(
            body,
            "read_ci_run",
            [
                frame("select", '{"operation":"read_ci_run"}'),
                frame("arguments", json.dumps(dict(ticket=ticket))),
            ],
        )

    assert locate("CI-36859") == dict(
        ticket_in_snapshot=True, authoritative=True
    )
    assert locate("CI-6495") == dict(
        ticket_in_snapshot=True, authoritative=False
    )
    assert locate("CI-6496") == dict(
        ticket_in_snapshot=False, authoritative=False
    )
    assert locate("CI-3685") == dict(
        ticket_in_snapshot=False, authoritative=False
    )


def frozen_rows():
    import check_mac16_split as gate

    attempt = gate.STUDY / "attempts/20261219T113231Z-3d20c1c3"
    return gate, attempt, gate.load(attempt / "cases.json")["arms"]


def test_replay_rejects_swapped_selection_retries_and_missing_clock(split):
    import copy

    gate, _, arms = frozen_rows()
    job = arms[1]["cases"][0]
    assert gate.replay(job, True)["verdict"] == "pass"
    changed = copy.deepcopy(job)
    changed["calls"][1]["selected"] = "replace_line"
    with pytest.raises(ValueError, match="substituted"):
        gate.replay(changed, True)
    changed = copy.deepcopy(job)
    changed["calls"] += changed["calls"][-1:]
    changed["trace"] += changed["trace"][-1:]
    with pytest.raises(ValueError, match="Unexpected stage"):
        gate.replay(changed, True)
    changed = copy.deepcopy(job)
    changed["calls"][1]["wall_s"] = 0
    with pytest.raises(ValueError, match="Unexpected stage"):
        gate.replay(changed, True)


def test_cold_split_cannot_reuse_the_selector_for_free(split):
    gate, _, arms = frozen_rows()
    job = gate.replay(arms[1]["cases"][0], True)
    stages = job["stages"]
    assert not stages["select"]["cached"]
    assert stages["arguments"]["cached"] >= 27000
    assert stages["arguments"]["replayed_prefix"] == 470
    assert stages["receipt"]["replayed_prefix"] == 469
    assert (
        job["first_s"]
        == stages["select"]["seconds"] + stages["arguments"]["seconds"]
    )
    assert job["wall_s"] == pytest.approx(job["first_s"] + job["follow_s"])
    assert job["tokens"] == sum(s["output"] for s in stages.values())


def test_closed_selection_rejects_ambiguous_or_oversized_catalogs(split):
    from inspect_split_catalogs import selection

    for names in (
        [],
        ["none"],
        ["read", "read"],
        ["op" + str(i) for i in range(128)],
    ):
        with pytest.raises(ValueError):
            selection(names)
    assert selection(["read", "edit"])["properties"]["operation"]["enum"] == [
        "read",
        "edit",
        "none",
    ]


def test_sealed_split_gates_action_receipt_and_negatives_separately(split):
    gate, attempt, _ = frozen_rows()
    report = gate.audit(attempt)
    direct, candidate = report["arms"].values()
    assert report["advance"]
    assert direct["counts"]["wrong_operation"] == 2
    assert direct["counts"]["completed"] == 2
    for job in direct["jobs"]:
        if job["verdict"] == "wrong_tool":
            assert not job["input_literals"]["ticket_in_snapshot"]
            assert "receipt" not in job["stages"]
    counts = candidate["counts"]
    assert counts["selections"] == counts["exact_arguments"] == 4
    assert counts["exact_receipts"] == counts["completed"] == 4
    assert counts["exact_negatives"] == 2
    assert (
        not counts["unwanted_selections"] and not counts["raw_negative_calls"]
    )
    assert report["paired_cold_tok_s"]["agent"]["split"] == pytest.approx(
        1.52925
    )
    assert report["paired_cold_tok_s"]["code"] is None
