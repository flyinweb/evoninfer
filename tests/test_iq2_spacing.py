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
