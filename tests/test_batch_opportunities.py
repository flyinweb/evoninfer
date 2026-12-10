"""Guard retrospective batching against impossible claims about ready slots."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from measure_m2_batch_opportunities import opportunity_groups  # noqa: E402


def test_grouping_never_uses_a_request_twice_or_steals_a_slot():
    """Respect admissions, rounding tolerance, turn dependencies and slot reuse."""

    def row(rid, ticket, slot, start, admit, rows=31):
        return dict(
            request_id=rid,
            ticket=ticket,
            session_slot=slot,
            entered_ms=start,
            admitted_ms=admit,
            new_rows=rows,
            native_attempts=1,
            prefill_s=0.2,
            decode_s=0.3,
        )

    rows = [
        row("cold", -1, 0, 0, 0, 3268),
        row("first", 1, 0, 0, 10),
        row("second", 2, 1, 5, 20),
        row("same-slot", 3, 0, 2, 30),
        row("too-late", 4, 2, 9, 40),
        row("same-ticket", 1, 3, 0, 50),
    ]
    groups = opportunity_groups(rows)
    assert groups[0]["requests"] == ["first", "second"]
    assert groups[0]["ideal_prefill_saved_s"] == pytest.approx(0.2)
    covered = [r for g in groups for r in g["requests"]]
    assert len(covered) == len(set(covered)) == 5
    with pytest.raises(ValueError):
        opportunity_groups(rows + [rows[0]])
