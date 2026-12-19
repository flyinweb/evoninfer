"""Require an actual 1K turn, the previous receipt and end-to-end accounting."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_mac16_delta

    return check_mac16_delta


@pytest.fixture
def agent():
    study = ROOT / "docs/performance/experiments/mac16-delta-2048/attempts"
    (path,) = study.glob("*/cases.json")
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
