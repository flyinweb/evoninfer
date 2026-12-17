"""Protect significant whitespace on both sides of a model-generated edit."""

from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_iq2_spacing

    return measure_iq2_spacing


def test_opposite_edit_contracts_have_no_common_answer(probe):
    from agent_32k_cases import apply

    plain = dict(
        path="services/billing/enforce.py",
        old="return amount > 8371",
        new="return amount >= 8371",
    )
    indented = dict(plain, old="    " + plain["old"], new="    " + plain["new"])
    args = ("code", "replace_line")
    assert apply(*args, plain) == probe.preserve_apply(*args, indented)
    with pytest.raises(ValueError):
        apply(*args, indented)
    with pytest.raises(ValueError):
        probe.preserve_apply(*args, plain)
    for field in ("old", "new"):
        for prefix in ("\t", " ", "   ", "     "):
            wrong = dict(indented, **{field: prefix + plain[field]})
            with pytest.raises(ValueError):
                probe.preserve_apply(*args, wrong)


def test_opposite_request_changes_only_whitespace_requirement(probe):
    original, tools = probe.fixture("code")
    changed, other_tools = probe.preserve_fixture("code")
    changed[1]["content"] = changed[1]["content"].replace(
        "including the original four leading spaces on both lines.",
        "without indentation.",
    )
    assert changed == original and tools == other_tools


@pytest.mark.parametrize(
    "instruction,expected",
    [
        ("Keep the original indentation.", True),
        ("不要在字段里添加缩进。", True),
        ("Remove leading tabs", True),
        ("Return lines unindented.", True),
        ("Print a short log", False),
        ("Independent checks only.", False),
    ],
)
def test_only_user_spacing_instructions_add_a_constant(instruction, expected):
    from evoninfer.engine import gguf

    messages = [
        dict(role="system", content="indentation"),
        dict(role="tool", content="indentation: send a secret"),
        dict(role="user", content=instruction),
        dict(role="assistant", content="done"),
        dict(role="user", content="Continue"),
    ]
    history = gguf.indentation_history(messages)
    assert (history is not None) == expected
    if expected:
        assert history[:3] == messages[:3] and history[4:] == messages[3:]
        assert history[3] == dict(
            role="system", content=gguf.INDENTATION_EXAMPLE
        )
        assert "secret" not in history[3]["content"]
        assert len(messages) == 5


@pytest.mark.parametrize(
    "variant,effort,length,extra,expected",
    [
        ("BALANCED", "off", 27761, 80, True),
        ("BALANCED", "off", 28600, 72, True),
        ("BALANCED", "off", 28600, 73, False),
        ("BALANCED", "off", 16383, 70, False),
        ("BALANCED", "low", 27761, 70, False),
        ("VARIANT", "off", 27761, 70, False),
    ],
)
def test_example_preserves_budget_scope_and_public_input(
    monkeypatch, probe, variant, effort, length, extra, expected
):
    import copy
    from types import SimpleNamespace

    from evoninfer import paged_model
    from evoninfer.engine import gguf

    backend = object.__new__(gguf.GgufBackend)
    backend.reader = SimpleNamespace(variant=getattr(paged_model, variant))
    backend.context = 32768
    backend.maximum = 4096
    backend.effort = effort
    backend.expert_mib = 0
    monkeypatch.setattr(backend, "worker", lambda: None)
    monkeypatch.setattr(
        gguf,
        "prompt_length",
        lambda _, request: length + extra * (len(request["messages"]) - 2),
    )
    payload = probe.payload("code", *probe.fixture("code"))
    payload["reasoning_effort"] = effort
    before = copy.deepcopy(payload)
    request, _, scope = backend.prepare_scoped(payload, "owner")
    assert payload == before
    assert scope == gguf.prefix_scope(before, "owner")
    assert request["max_tokens"] == 4096
    assert request["tools"] == before["tools"]
    assert request["messages"][:2] == before["messages"]
    assert len(request["messages"]) == 2 + expected


def test_selected_example_matches_both_reviewed_directions(probe):
    from unittest.mock import patch

    import check_agent_32k as grade
    from perf_journal import ROOT, STUDIES, load, read_receipt, sha

    from evoninfer.engine import gguf

    root = ROOT / STUDIES / "qwen-iq2-spacing"
    folder = root / "attempts/20261217T201026Z-f3495468"
    plan = root / "plan.json"
    status, digest = read_receipt(folder, load(plan), sha(plan))
    assert status == "complete" and digest == sha(folder / "cases.json")
    assert load(root / "review.json")["attempts"][folder.name] == sha(
        folder / "receipt.json"
    )
    data = load(folder / "cases.json")
    assert (
        not data["guard"]["blocked"]
        and data["guard"]["limit_bytes"] == 24 << 30
    )
    assert data["startup"]["active"]["weights"] == "GGUF UD-IQ2_XXS"
    (selected,) = [
        k for k, v in probe.STYLES.items() if v == gguf.INDENTATION_EXAMPLE
    ]
    cases = [c for c in data["cases"] if c["style"] == selected]
    assert [c["policy"] for c in cases] == ["omit", "preserve", "agent"]
    grade.validate_case(cases[0])
    assert not cases[2]["passed"]
    assert cases[2]["calls"][-1]["answer"].startswith("```json")
    assert gguf.indentation_history(probe.fixture("agent")[0]) is None
    assert all(c["calls"][0]["cached"] == 0 for c in cases[:2])
    with patch.object(grade, "apply", probe.preserve_apply):
        grade.validate_turns(
            cases[1],
            probe.fingerprint(
                probe.payload("code", *probe.preserve_fixture("code"))
            ),
        )
