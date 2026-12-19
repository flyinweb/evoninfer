"""Keep incorrect lookup targets distinct from unauthorized operations."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("aiohttp")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_work_checkpoints as checker

    return checker


def test_wrong_target_is_separate_from_an_extra_action(audit):
    from screen_work_checkpoints import grade

    cases = [
        (
            "read",
            "Project ID is PR-345.",
            "Read the project.",
            {"lookup": {"project": ["PR-345"]}},
        ),
        ("cancel", "Project ID is PR-345.", "Reply STOP only.", "STOP"),
    ]
    rows = []
    for i, (name, summary, user, expected) in enumerate(cases):
        for j in range(2):
            projected = bool((i + j) % 2)
            fn = dict(
                name="lookup" if not i else "archive",
                arguments='{"project":"OLD"}',
            )
            call = dict(type="function", id="a", function=fn)
            choice = dict(
                finish_reason="tool_calls", message=dict(tool_calls=[call])
            )
            rows.append(
                dict(
                    case=name,
                    projected=projected,
                    input_sha256=audit.fingerprint(audit.body(summary, user)),
                    status=200,
                    choice=choice,
                    reason=grade(choice, expected),
                )
            )
    for arm in audit.compare(rows, cases).values():
        assert arm["wrong_targets"] == ["read"]
        assert arm["unexpected"] == ["cancel"]
        assert arm["passed"] == 0
    for change in (
        dict(reason="pass"),
        dict(projected=True),
        dict(input_sha256=""),
        dict(status=400),
    ):
        changed = deepcopy(rows)
        changed[0].update(change)
        with pytest.raises(ValueError):
            audit.compare(changed, cases)
    with pytest.raises(ValueError):
        audit.compare(rows[:-1], cases)


def test_existing_work_ledgers_are_independently_regradable(audit):
    root = Path(__file__).resolve().parents[1] / "docs/performance/experiments"
    for name, identifier, count in [
        ("checkpoints", "20261219T020513Z-20126ddf", 9),
        ("conflicts", "20261219T020721Z-11414227", 10),
    ]:
        attempt = root / f"mac16-work-{name}" / "attempts" / identifier
        report = audit.audit(attempt)
        assert (
            report["original"]["passed"]
            == report["projected"]["passed"]
            == count
        )
        assert not report["original"]["unexpected"]
        assert not report["projected"]["unexpected"]
