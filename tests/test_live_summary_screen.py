"""The live Work experiment must not forward generated actions."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def screen(monkeypatch):
    pytest.importorskip("aiohttp")
    pytest.importorskip("playwright")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_work_live

    return screen_work_live


def events(delta, finish="stop"):
    event = dict(
        choices=[dict(delta=delta, finish_reason=finish)],
        usage=dict(prompt_tokens=26220, completion_tokens=8),
    )
    return b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n"


def test_live_no_repeated_receipt(screen):
    text = list(screen.notes())
    assert len(text) == 14 and text[0].count(screen.RECEIPT) == 1
    assert screen.RECEIPT not in "".join(text[1:]) + screen.RECALL
    reply = screen.inspect_events(events(dict(content=screen.RECEIPT)))
    assert reply["exact_receipt"] and reply["prompt"] == 26220
    assert screen.RECEIPT not in str(reply)


def test_live_stream_blocks_calls_and_truncation(screen):
    for raw in (
        events(dict(content="Hi", tool_calls=[{}])),
        events(dict(content="Hi", function_call={"name": "open"})),
        events(dict(content="<tool_call>")),
        events(dict(content="Hi"), "length"),
        events(dict(content="Hi")).split(b"data: [DONE]")[0],
    ):
        with pytest.raises(ValueError):
            screen.inspect_events(raw)


def test_recall_needs_exact_post_summary_answer_and_ui(screen):
    from check_work_live import recall

    note = next(screen.notes())
    ok = dict(screen.inspect_events(events(dict(content="OK"))), summary=False)
    summary = dict(ok, summary=True, prompt=17000)
    answer = dict(
        screen.inspect_events(events(dict(content=screen.RECEIPT))),
        summary=False,
    )
    answer["prompt"] = 18000
    data = dict(
        streams=[ok, summary, answer],
        inputs=[screen.sha(note), screen.sha(screen.RECALL)],
        recalled=True,
        visible=True,
        blocked=[],
    )
    assert recall(data)["summaries"] == 1
    for bad in (
        dict(data, streams=[ok, answer, summary]),
        dict(data, streams=[ok, summary, dict(answer, prompt=28000)]),
        dict(data, streams=[dict(ok, prompt=8000), summary, answer]),
        dict(data, visible=False),
        dict(data, streams=[ok, summary, dict(answer, answer_sha256="wrong")]),
        dict(data, inputs=[screen.sha(note), screen.sha(screen.RECEIPT)]),
        dict(data, blocked=["tool-call"]),
    ):
        with pytest.raises(ValueError):
            recall(bad)
