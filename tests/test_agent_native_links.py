"""Native counters must match exactly one external API request in the same worker."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from map_agent_native_calls import link_arm  # noqa: E402


def test_links_use_exact_phase_pairs_and_preserve_turn_order():
    first = {"prefill_seconds": 1.125, "decode_seconds": 2.5}
    second = {"prefill_seconds": 1.125, "decode_seconds": 2.501}
    requests = [dict(id="r1", metrics=first), dict(id="r2", metrics=second)]
    arm = dict(
        seed=5,
        profile="example",
        trial={"cases": [dict(index=3, requests=requests)]},
        joint=[second, first],
    )
    linked = link_arm(arm, "joint")["linked"]
    assert [r["request_id"] for r in linked] == ["r2", "r1"]
    assert [r["turn"] for r in linked] == [2, 1]

    for replacement in (
        first,
        {"prefill_seconds": 1.125, "decode_seconds": 2.5009},
    ):
        wrong = copy.deepcopy(arm)
        wrong["trial"]["cases"][0]["requests"][1]["metrics"] = replacement
        with pytest.raises(ValueError, match="unique"):
            link_arm(wrong, "joint")
    arm["joint"] = [first, first]
    with pytest.raises(ValueError, match="unique"):
        link_arm(arm, "joint")
