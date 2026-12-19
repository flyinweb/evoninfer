"""No model loads. Protect the two incompatible line shapes and abstention tests."""

import re
from pathlib import Path

import pytest


@pytest.fixture
def lines(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_lines

    return measure_mac16_lines


def test_distinct_tasks_and_strict_grading(lines):
    digests = set()
    for task in lines.TASKS[:4]:
        _, number, spaces, positive = task
        messages, tools = lines.fixture(task)
        system = messages[0]["content"]
        original = lines.source.fixture("code", "fork")[0][0]["content"]
        assert (
            system.partition("Project reference examples:")[2]
            == original.partition("Project reference examples:")[2]
        )
        assert system.count("# services/billing/rule_") == 192
        assert ("Never call tools." in system) != positive
        body = lines.source.payload("code", messages, tools)
        assert "tool_choice" not in body and number not in str(tools)
        assert messages[1]["content"].count("amount > " + number) == 1
        digests.add(lines.cases.fingerprint(body))
        props = tools[0]["function"]["parameters"]["properties"]
        assert "pattern" not in props["path"]
        for count in (0, 1, 3, 4, 5):
            old = " " * count + "return amount > " + number
            new = old.replace(">", ">=")
            args = dict(path="services/billing/enforce.py", old=old, new=new)
            for field in ("old", "new"):
                pattern = props[field]["pattern"]
                assert bool(re.fullmatch(pattern, args[field])) == (
                    count == spaces
                )
                assert not re.fullmatch(pattern, args[field] + "\nextra")
                assert not re.fullmatch(pattern, " " * spaces + "\tcode")
            if positive and count == spaces:
                assert (
                    lines.grader(task)("code", "replace_line", args)["status"]
                    == "fixed"
                )
            else:
                with pytest.raises(ValueError):
                    lines.grader(task)("code", "replace_line", args)
    assert len(digests) == 4
    assert lines.fixture(lines.TASKS[-1]) == lines.source.fixture(
        "agent", "fork"
    )


def test_trace_and_abstention(lines):
    for values in ([], ["0 2 9"], ["1 1 9"], ["1 2 0"]):
        with pytest.raises(ValueError):
            lines.check_trace(values, True, False)
    assert lines.check_trace(["1 2 9"], True, False) == [[1, 2, 9]]
    assert lines.check_trace([], True, True) == []
    row = dict(text="6143", raw_calls=[], finish="stop")
    assert not lines.attempted(row)
    assert lines.attempted(dict(row, raw_calls=[{}]))
    assert lines.attempted(dict(row, finish="tool_calls"))
    assert lines.attempted(dict(row, text="<tool_call>"))
