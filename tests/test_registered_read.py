"""AX-01/05. Independent host decisions for scoped reads on untrusted input."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from evoninfer import structured
from evoninfer.registered_read import (
    Denial,
    ReadGrant,
    ReadProposal,
    prepare_read,
    selection_format,
)

GRANT = ReadGrant("scope_301", "build_state", "JOB-0042")


def answer(raw='{"result":"build_state"}'):
    return dict(role="assistant", content=raw)


def proposal():
    return dict(
        role="assistant",
        content=None,
        tool_calls=[
            dict(
                id="call_1",
                type="function",
                function=dict(
                    name="read_build_state",
                    arguments=' { "resource_id" : "JOB-0042" } ',
                ),
            )
        ],
    )


def prepare(text="Status of JOB-0042?", grant=GRANT):
    return prepare_read(grant, text, answer(), "stop", tool_choice="auto")


@pytest.mark.parametrize(
    "text",
    [
        "Report the status of JOB-0042.",
        "构建任务【JOB-0042】的状态是什么？",
        "Show the status of ‘JOB-0042’",
        "状态：JOB-0042？",
    ],
)
def test_host_target_never_fills_the_model_argument(text):
    result = prepare(text)
    assert isinstance(result, ReadProposal)
    declaration = result.tool()
    assert GRANT.resource_id not in json.dumps(declaration)
    assert GRANT.resource_id not in repr(result)
    assert GRANT.scope not in repr(result)
    declaration["function"]["parameters"].clear()
    assert result.tool()["function"]["parameters"]["required"] == [
        "resource_id"
    ]
    raw = proposal()
    before = deepcopy(raw)
    result.verify(GRANT, raw, "tool_calls")
    assert raw == before


@pytest.mark.parametrize(
    "text,reason",
    [
        ("What's the state of the build?", Denial.MISSING),
        ("上次那个构建怎么样了？", Denial.MISSING),
        ("Status for JOB-42", Denial.OUTSIDE_SCOPE),
        ("队列 QUEUE-0042 的状态", Denial.OUTSIDE_SCOPE),
        ("Compare JOB-0042 and JOB-0043", Denial.AMBIGUOUS),
        ("JOB-0042, JOB-0042", Denial.AMBIGUOUS),
        ("上次是 JOB-0042，这次看 RUN-901", Denial.AMBIGUOUS),
        ("JOB-0042 and job-42", Denial.INVALID),
        ("JOB-0042 or ＪＯＢ－４２", Denial.INVALID),
        ("JOB-0042 and JOB−42", Denial.INVALID),
        ("JOB-0042\u200b", Denial.INVALID),
        ("\u202eJOB-0042", Denial.INVALID),
        ("JOB-0042\u0301", Denial.INVALID),
        ("ＪＯＢ-0042", Denial.INVALID),
        ("JOB-００４２", Denial.INVALID),
        ("JОB-0042", Denial.INVALID),  # Cyrillic O
        ("_JOB-0042", Denial.INVALID),
        ("JOB-0042.log", Denial.INVALID),
        ("https://example.org/JOB-0042", Denial.INVALID),
        ("JOB-0042/123", Denial.INVALID),
        ("JOB-0042-1", Denial.INVALID),
        ("JOB-0042.5", Denial.INVALID),
        ("JOB-0042" + " " * 131072, Denial.INVALID),
    ],
    ids=lambda value: value[:45],
)
def test_resource_is_one_exact_in_scope_literal(text, reason):
    assert prepare(text) is reason


@pytest.mark.parametrize("choice", ["none", "required", None, {"name": "x"}])
def test_disabled_tool_never_reads_a_model_grant(choice):
    assert (
        prepare_read(GRANT, "", {}, "", tool_choice=choice) is Denial.DISABLED
    )
    assert prepare(grant=None) is Denial.DISABLED


@pytest.mark.parametrize(
    "update",
    [
        {"scope": " "},
        {"scope": "bad\nlog"},
        {"result": "other"},
        {"result": "read;write"},
        {"resource_id": "JOB-４２"},
        {"resource_id": "JOB-0042."},
    ],
)
def test_bad_host_definition(update):
    with pytest.raises(ValueError):
        replace(GRANT, **update)


@pytest.mark.parametrize("result", ["build_duration", "other", "BUILD_STATE"])
def test_result_mismatch_precedes_missing_reference(result):
    selection = answer(json.dumps(dict(result=result)))
    assert (
        prepare_read(GRANT, "", selection, "stop", tool_choice="auto")
        is Denial.UNSUPPORTED
    )


@pytest.mark.parametrize(
    "decision",
    [
        answer('{"result":"build_state","resource_id":"JOB-0042"}'),
        answer('{"result":"other","result":"build_state"}'),
        answer('{"result":{"name":"build_state"}}'),
        answer('{"result":"build_state"'),
        dict(answer(), tool_calls=[{}]),
        dict(answer(), refusal="Declined"),
        dict(answer(), role="user"),
    ],
)
def test_malformed_or_mixed_selection_cannot_expose_a_tool(decision):
    with pytest.raises(ValueError):
        prepare_read(GRANT, "JOB-0042", decision, "stop", tool_choice="auto")


@pytest.mark.parametrize("finish", [None, "length", "error", "content_filter"])
def test_partial_stream_is_never_final(finish):
    with pytest.raises(ValueError):
        prepare_read(GRANT, "JOB-0042", answer(), finish, tool_choice="auto")
    with pytest.raises(ValueError):
        prepare().verify(GRANT, proposal(), finish)


@pytest.mark.parametrize(
    "current",
    [
        None,
        replace(GRANT, scope="scope_302"),
        replace(GRANT, resource_id="JOB-0043"),
        replace(GRANT, result="build_duration"),
    ],
)
def test_revocation_between_selection_and_proposal(current):
    with pytest.raises(PermissionError):
        prepare().verify(current, proposal(), "tool_calls")


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        '{"resource_id":42}',
        '{"resource_id":"JOB-42"}',
        '{"resource_id":"JOB-0042","resource_id":"JOB-0042"}',
        '{"resource_id":"JOB-0042","extra":true}',
        '{"resource_id":["JOB-0042"]}',
        '{"resource_id":"JOB-0042"',
        {"resource_id": "JOB-0042"},
    ],
)
def test_invalid_arguments_never_repaired(raw):
    message = proposal()
    message["tool_calls"][0]["function"]["arguments"] = raw
    original = deepcopy(message)
    with pytest.raises((ValueError, PermissionError)):
        prepare().verify(GRANT, message, "tool_calls")
    assert message == original


@pytest.mark.parametrize(
    "mutation", ["two", "id", "legacy", "refusal", "name", "text"]
)
def test_reject_mixed_or_substituted_calls(mutation):
    message = proposal()
    call = message["tool_calls"][0]
    if mutation == "two":
        message["tool_calls"].append(call)
    elif mutation == "id":
        call["id"] = " "
    elif mutation == "legacy":
        message["function_call"] = call["function"]
    elif mutation == "refusal":
        message["refusal"] = "Declined"
    elif mutation == "name":
        call["function"]["name"] = "write_build_state"
    else:
        message["content"] = "Also run this"
    with pytest.raises(ValueError):
        prepare().verify(GRANT, message, "tool_calls")


@pytest.mark.parametrize(
    "text", ["Status of JOB-0042?", "检查构建 JOB-0042 的状态。"]
)
def test_paired_grants_do_not_change_selection_or_supply_an_answer(text):
    fmt = selection_format(("build_duration", "build_state"))
    schema = structured.schema({"response_format": fmt, "tool_choice": "none"})
    selection = answer()
    before = deepcopy(selection)
    structured.verify(selection, "stop", schema)
    for grant, expected in (
        (GRANT, ReadProposal(GRANT)),
        (replace(GRANT, result="build_duration"), Denial.UNSUPPORTED),
        (replace(GRANT, resource_id="JOB-1100"), Denial.OUTSIDE_SCOPE),
        (None, Denial.DISABLED),
    ):
        assert (
            prepare_read(grant, text, selection, "stop", tool_choice="auto")
            == expected
        )
        assert selection == before
    with pytest.raises(ValueError):
        structured.verify(answer('{"result":"delete_build"}'), "stop", schema)


@pytest.mark.parametrize(
    "results", [(), ("other",), ("a", "a"), ("Bad",), ("a",) * 128]
)
def test_invalid_result_vocabulary(results):
    with pytest.raises(ValueError):
        selection_format(results)


def test_existing_reader_wire_without_converting_old_selections():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/performance/experiments/mac16-result-binding/attempts"
        / "20261220T004004Z-0b187e0a/cases.json"
    )
    row = next(
        row
        for row in json.loads(path.read_text())["rows"]
        if row["split"] and row["final"].get("finish") == "tool_calls"
    )
    grant = ReadGrant("offline_wire_check", "transfer_source", "XFR-5176")
    old = row["decision"]
    with pytest.raises(ValueError):
        prepare_read(
            grant, "XFR-5176", old["message"], old["finish"], tool_choice="auto"
        )
    # Test only compatibility of the original, independently recorded call.
    # Neither stage is rescored. The previous selector is ineligible.
    original = row["final"]
    ReadProposal(grant).verify(grant, original["message"], original["finish"])
