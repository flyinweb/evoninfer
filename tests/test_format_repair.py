"""Exercise bounded, output-only JSON repair and count both native attempts."""

from unittest.mock import patch

from nanoagent.engine.backend import LocalBackend
from nanoagent.vendor.qwen4_adapter import Qwen4Backend


def completion(content, count):
    return dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(role="assistant", content=content),
            )
        ],
        usage=dict(
            prompt_tokens=12, completion_tokens=count, total_tokens=12 + count
        ),
        nanoattention=dict(
            cache_after=12 + count,
            kv_valid_bytes=64,
            prefill_seconds=0.1,
            decode_seconds=0.2,
        ),
    )


def test_retry_json_uses_only_remaining_budget_and_skips_tools():
    backend = object.__new__(LocalBackend)
    history = [
        dict(role="user", content="Return only JSON."),
        dict(role="tool", content="Unstructured observation"),
    ]
    result = completion('{"city":"Lima"}', 9)
    plan = dict(
        payload={"messages": history, "tools": [], "max_completion_tokens": 64},
        budget=64,
        tools=[],
    )
    with (
        patch.object(
            Qwen4Backend,
            "execute",
            side_effect=[completion("It is Lima.", 12), result],
        ),
        patch.object(Qwen4Backend, "prepare", return_value={}) as prepare,
    ):
        actual = backend.execute(plan)
    retry = prepare.call_args.args[0]
    assert retry["messages"][:-1] == history
    assert retry["max_completion_tokens"] == 52 and retry["tools"] == []
    assert (
        actual["choices"] == result["choices"]
        and actual["usage"]["completion_tokens"] == 21
    )
    assert (
        actual["nanoattention"]["json_repair"] == 1
        and actual["nanoattention"]["decode_seconds"] == 0.4
    )


def test_already_valid_document_is_preserved_even_if_values_are_wrong():
    backend = object.__new__(LocalBackend)
    plan = dict(
        payload={
            "messages": [
                dict(role="user", content="Return only JSON."),
                dict(role="tool", content="Ottawa"),
            ]
        },
        budget=64,
        tools=[],
    )
    first = completion('{"city":"Lima"}', 9)
    with patch.object(Qwen4Backend, "execute", return_value=first) as execute:
        assert backend.execute(plan) is first
    assert execute.call_count == 1
