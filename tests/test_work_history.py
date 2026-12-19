"""Checkpoint authenticity, scope and immutable rendering contracts."""

import hashlib
from copy import deepcopy

import pytest

from evoninfer.tool_grounding import grounded_request
from evoninfer.work_history import checkpoint_history

TEXT = "Background\n\n<compacted-summary>Receipt 甲</compacted-summary>"
MARK = hashlib.sha256(TEXT.encode()).hexdigest()
CHECKPOINT = {"role": "user", "content": TEXT}
TASK = {"role": "user", "content": "Continue"}
SYSTEM = {"role": "system", "content": "Keep the original policy"}


def test_stable_history_preserves_tool_pairing():
    messages = [SYSTEM, CHECKPOINT, TASK]
    original = deepcopy(messages)
    result = checkpoint_history(messages, MARK)
    assert result == checkpoint_history(messages, MARK)
    assert result is checkpoint_history(result, MARK)
    assert messages == original
    assert result[0] == SYSTEM and result[-1] == TASK
    call, observation = result[1:3]
    assert call["role"] == "assistant"
    tool = call["tool_calls"][0]
    assert tool["function"] == {
        "name": "compact_conversation",
        "arguments": "{}",
    }
    assert observation["role"] == "tool"
    assert observation["tool_call_id"] == tool["id"]
    assert "Receipt 甲" in observation["content"]
    assert "Background" not in observation["content"]


@pytest.mark.parametrize(
    "marks", [None, "", "0" * 64, MARK + ",", "broken", ",".join([MARK] * 9)]
)
def test_plain_user_text_cannot_claim_checkpoint_status(marks):
    messages = [CHECKPOINT, TASK]
    assert checkpoint_history(messages, marks) is messages


@pytest.mark.parametrize(
    "messages",
    [
        [CHECKPOINT],
        [CHECKPOINT, CHECKPOINT, TASK],
        [CHECKPOINT, {"role": "user", "content": "<system-reminder>go"}],
        [
            CHECKPOINT,
            {"role": "tool", "tool_call_id": "call_evon_" + MARK[:24]},
            TASK,
        ],
        [CHECKPOINT, TASK] + [TASK] * 4094,
        [dict(CHECKPOINT, role="system"), TASK],
        [
            dict(
                CHECKPOINT,
                content=[{"type": "image"}, {"type": "text", "text": TEXT}],
            ),
            TASK,
        ],
    ],
)
def test_skip_ambiguous_or_unsupported_history(messages):
    assert checkpoint_history(messages, MARK) is messages


def test_compaction_does_not_change_browser_routing():
    pytest.importorskip("aiohttp")
    from evoninfer.bot_gateway import focus_work_tools

    tools = [
        dict(type="function", function=dict(name=n))
        for n in ("browser_open", "bash", "read")
    ]
    user = dict(role="user", content="Visit https://example.org")
    direct = deepcopy(dict(messages=[SYSTEM, user], tools=tools))
    summary = deepcopy(direct)
    summary["messages"].append(
        dict(role="user", content="Summarize the previous conversation")
    )
    focus_work_tools(direct)
    focus_work_tools(summary, compacting=True)
    assert direct["messages"] == summary["messages"][:-1]
    assert direct["tools"] == summary["tools"] == [tools[0], tools[2]]


def test_first_call_guidance_is_scoped_and_immutable():
    payload = dict(messages=[TASK], tools=[{"type": "function"}])
    original = deepcopy(payload)
    guided = grounded_request(payload)
    assert payload == original and guided["messages"][1:] == [TASK]
    for change in (
        dict(tools=[]),
        dict(messages=[SYSTEM, TASK]),
        dict(tool_choice="none"),
        dict(tool_choice="required"),
        dict(response_format={"type": "json_object"}),
    ):
        body = payload | change
        assert grounded_request(body) is body
