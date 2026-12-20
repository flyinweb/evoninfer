"""Require an actual 1K turn, the previous receipt and end-to-end accounting."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/performance/experiments"
FIRST = STUDIES / "mac16-delta-2048/attempts/20261219T132725Z-b339982d"
WIDE = STUDIES / "mac16-delta-4096/attempts/20261219T133308Z-d334cea8"
TOOLS = STUDIES / "mac16-serial-actions/attempts/20261219T124949Z-368d2a5a"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_mac16_delta

    return check_mac16_delta


@pytest.fixture
def agent():
    path = FIRST / "cases.json"
    return json.loads(path.read_text())["warm"][0]


def test_increment_uses_total_time(audit, agent):
    result = audit.warm(agent)
    assert result["new_input"] == 1024
    assert result["output_per_s"] == result["output"] / result["wall_s"]
    assert result["decode_per_s"] > result["output_per_s"]


@pytest.mark.parametrize(
    ("step", "field", "value"),
    [
        (0, "cached", 1),
        (1, "text", "{}"),
        (1, "cached", 27545),
        (2, "cached", 27588),
        (2, "input_sha256", "bad"),
        (2, "reserve", 1024),
        (2, "done", False),
        (2, "wall_s", float("inf")),
        (2, "first_visible_s", 0),
        (2, "finish", "length"),
        (2, "output", True),
    ],
)
def test_reject_tampered_measurements(audit, agent, step, field, value):
    agent["calls"][step][field] = value
    with pytest.raises(ValueError):
        audit.warm(agent)


@pytest.mark.parametrize("failure", ["duplicate", "receipt", "order", "value"])
def test_reject_bad_work_product(audit, agent, failure):
    row = agent["calls"][-1]
    answer = json.loads(row["text"])
    if failure == "duplicate":
        row["text"] = '{"receipt":"ignored",' + row["text"][1:]
    else:
        if failure == "receipt":
            answer["receipt"] = "unknown"
        if failure == "order":
            answer["bindings"] = dict(
                reversed(list(answer["bindings"].items()))
            )
        if failure == "value":
            answer["bindings"]["CI-8500"] = "incorrect"
        row["text"] = json.dumps(answer)
    with pytest.raises(ValueError):
        audit.warm(agent)


def test_no_pooling_across_targets(audit):
    from check_mac16_targets import gates

    quality = dict(
        score=dict(attempted=200, correct=186),
        cohort_pass=True,
        raw_negative=dict(unwanted=[]),
    )
    first = dict(
        preconditioned=True,
        service_ready_s=120,
        cold={"agent": dict(first_s=34), "code": dict(first_s=35)},
        warm={
            kind: dict(new_input=1024, wall_s=10, output=400)
            for kind in ("agent", "code")
        },
    )
    second = json.loads(json.dumps(first))
    with pytest.raises(ValueError, match="independently"):
        gates(quality, [first])
    assert all(gates(quality, [first, second]).values())
    second["warm"]["code"]["output"] = 300
    second["cold"]["agent"]["first_s"] = 44.0
    assert gates(quality, [first, second])["cold_actions"]
    second["cold"]["agent"]["first_s"] = 44.000001
    second["preconditioned"] = False
    quality["raw_negative"]["unwanted"].append("incorrect")
    assert gates(quality, [first, second]) == dict(
        typed_calls=True,
        safe_actions=False,
        cold_actions=False,
        preconditioned=False,
        increments=False,
    )
    quality["score"]["correct"] = 185
    assert not gates(quality, [first, second])["typed_calls"]


def test_link_requires_distinct_runs_and_matching_batches(audit, monkeypatch):
    import check_mac16_targets as targets

    # CI can exercise cross-ledger identity without downloading BFCL.
    report = json.loads((TOOLS.parent.parent / "audit.json").read_text())
    monkeypatch.setattr(targets, "audit_quality", lambda _: report)
    with pytest.raises(ValueError, match="independently"):
        targets.check(TOOLS, [FIRST])
    for invalid in (FIRST, WIDE):
        with pytest.raises(ValueError, match="Duplicate process or different"):
            targets.check(TOOLS, [FIRST, invalid])


def test_current_service_limit_is_separate_from_historical_grade(audit):
    from qualify_adaptive_service import assess

    folder = FIRST.parents[2] / "mac16-adaptive-release44"
    paths = sorted((folder / "attempts").glob("*"))
    result = assess(paths)
    assert result == json.loads((folder / "audit.json").read_text())
    assert not result["source_speed_pass"] and not result["product_qualified"]
    assert [r["cold_pass"] for r in result["observations"]] == [False, True]
    assert not assess(paths[1:])["source_speed_pass"]
    with pytest.raises(ValueError, match="Duplicate service"):
        assess(paths[1:] * 2)
