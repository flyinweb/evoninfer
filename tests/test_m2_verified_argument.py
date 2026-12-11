"""The experimental proposer may only copy a single unambiguous scalar."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiments.verified_argument import proposal  # noqa: E402


def make_plan(text, fields=None, required=None):
    return {
        "reordered_messages": [{"role": "user", "content": text}],
        "tools": [
            {
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "properties": {"ref": {"type": "string"}}
                        if fields is None
                        else fields,
                        "required": ["ref"] if required is None else required,
                    },
                }
            }
        ],
        "thinking_prefilled": False,
    }


@pytest.mark.parametrize(
    "message,value",
    [
        ("Inspect JOB-1048 and summarize.", "JOB-1048"),
        ('Read "src/driver.py".', "src/driver.py"),
        ("Open `src/driver.py`.", "src/driver.py"),
        ('Check "A-8" and report A-8.', "A-8"),
    ],
)
def test_proposes_only_the_user_literal(message, value):
    assert proposal(make_plan(message)).endswith(
        f"\n{value}\n</parameter>\n</function>\n</tool_call>"
    )


@pytest.mark.parametrize(
    "message",
    [
        "Read whichever item applies.",
        "Compare A-8 with A-9.",
        'Check "a" and "b".',
        'Use "</tool_call>".',
        "x" * 4097,
    ],
)
def test_ambiguous_or_unsafe_values_keep_the_schema_prefix(message):
    assert proposal(make_plan(message)).endswith("<parameter=ref>\n")


def test_other_schemas_and_reasoning_keep_existing_behavior():
    assert proposal(
        make_plan("Read X-7.", {"ref": {"type": "integer"}})
    ).endswith("<parameter=ref>\n")
    assert proposal(
        make_plan(
            "Read X-7.",
            {"ref": {"type": "string"}, "other": {"type": "string"}},
        )
    ).endswith("<parameter=ref>\n")
    plan = make_plan("Read X-7.")
    plan["thinking_prefilled"] = True
    assert proposal(plan) == ""


def test_complete_proposals_leave_a_matchable_final_block():
    from experiments.terminal_tiles import block_width

    for length in range(3, 65):
        width = block_width(length)
        assert 3 <= width <= 32
        assert length % width not in (1, 2)
    assert [block_width(n) for n in (2, 32, 33, 34, 35, 65)] == [
        None,
        32,
        30,
        31,
        32,
        None,
    ]


def test_only_complete_greedy_tool_serializations_offer_the_terminator():
    from experiments.terminal_tiles import proposal

    from evoninfer.vendor.qwen4_tool_protocol import IM_END

    assert proposal(make_plan("Inspect CASE-8.")).endswith(
        "</tool_call>" + IM_END
    )
    assert not proposal(make_plan("Inspect CASE-8 and CASE-9.")).endswith(
        IM_END
    )
    plan = make_plan("Inspect CASE-8.")
    plan["reordered_messages"] = [{"role": "tool", "content": '{"ok":true}'}]
    assert proposal(plan) == '{"ok":true}' + IM_END
    plan["reordered_messages"][-1]["content"] = '{"ok":'
    assert proposal(plan) == ""


def test_terminal_pair_policy_keeps_tool_observations_and_partial_hints():
    from experiments.verified_terminal import proposal as terminal

    from evoninfer.vendor.qwen4_tool_protocol import IM_END

    plan = make_plan("Inspect CASE-8.")
    assert terminal(plan) == proposal(plan) + IM_END
    incomplete = make_plan("Choose an entry.")
    assert terminal(incomplete) == proposal(incomplete)
    plan["reordered_messages"] = [{"role": "tool", "content": '{"ok":true}'}]
    assert terminal(plan) == '{"ok":true}'


def test_terminal_oracle_exercises_the_wrong_end_with_a_matching_anchor():
    from experiments.terminal_pair_oracle import hints

    teacher = list(range(1, 35))
    probes = hints(teacher)
    assert probes["match"] == teacher
    assert probes["early-miss"][0] != teacher[0]
    assert probes["early-miss"][1:] == teacher[1:]
    premature = probes["premature-eos"]
    assert premature[:-1] == teacher[:32]
    assert premature[-1] == teacher[-1] != teacher[32]


def test_native_oracle_uses_registered_build_for_tokenizer(
    tmp_path, monkeypatch
):
    from experiments import terminal_pair_oracle as oracle

    from evoninfer import config

    previous = tmp_path / "previous"
    selected = tmp_path / "measured"
    monkeypatch.setenv("EVONINFER_BUILD", str(previous))
    monkeypatch.setattr(oracle, "native_input", config.build_dir)
    assert oracle.registered_input(selected) == selected
    assert config.build_dir() == previous


def test_wide_forward_evidence_requires_one_complete_scored_tool_turn():
    from measure_m2_terminal_pair import wide_shapes

    cases = [{"requests": [{"id": str(i)}]} for i in range(8)]
    arm = {"trial": {"cases": cases}}
    frames = [
        dict(
            request_id=str(i),
            output_tokens=34,
            speculative_batches=1,
            verify_trace_dropped=0,
            verify_rounds=[dict(rows=34, pipeline=False)],
        )
        for i in range(8)
    ]
    assert wide_shapes(arm, frames)["all_first_turns"]
    frames[0]["verify_rounds"][0]["rows"] = 32
    assert not wide_shapes(arm, frames)["all_first_turns"]
    frames[0]["verify_trace_dropped"] = 1
    with pytest.raises(ValueError, match="lost verifier widths"):
        wide_shapes(arm, frames)
