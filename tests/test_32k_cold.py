"""Check the prospective cold 32K decision against real and corrupted observations."""

from pathlib import Path

import pytest


@pytest.fixture
def ledger(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_32k_cold as gate

    data, _ = gate.reviewed("qwen-32k-cold-batch", "20261217T161234Z-6a492fcc")
    return gate, data


def test_cold_counts_all_three_requests_per_job(ledger):
    gate, data = ledger
    result = gate.comparison(data, (512, 1024, 2048))
    assert result["output_tok_s"] == pytest.approx(169 / 96.957, abs=0.0001)
    assert result["prefill_s"] == pytest.approx([101.191, 92.693], abs=0.001)


@pytest.mark.parametrize(
    "violation",
    [
        "warm",
        "missing",
        "guard",
        "checkpoints",
        "grade",
        "order",
        "slow",
        "tie",
        "wall",
        "width",
        "nan",
    ],
)
def test_reject_ineligible_runs(ledger, violation):
    gate, data = ledger
    reference, _, candidate = data["arms"]
    first = candidate["cases"][0]["calls"][0]
    if violation == "warm":
        first["cached"] = 1
    elif violation == "missing":
        reference["cases"].pop()
    elif violation == "guard":
        candidate["guard"]["peak_bytes"] = 12 << 30
    elif violation == "checkpoints":
        candidate["startup"]["active"]["recurrent_checkpoints"] = 4
    elif violation == "grade":
        candidate["cases"][1]["calls"][2]["answer"] = "wrong"
    elif violation == "order":
        data["arms"].reverse()
    elif violation == "slow":
        first.update(prefill_s=49.7, wall_s=50)
    elif violation == "tie":
        first.update(
            prefill_s=reference["cases"][0]["calls"][0]["prefill_s"], wall_s=51
        )
        candidate["cases"][1]["calls"][0]["prefill_s"] = 35
    elif violation == "wall":
        candidate["cases"][1]["calls"][2]["wall_s"] += 20
    elif violation == "width":
        candidate["startup"]["active"]["prompt_microbatch"] = 512
    elif violation == "nan":
        first["prefill_s"] = float("nan")
    with pytest.raises(ValueError):
        gate.comparison(data, (512, 1024, 2048))


def test_agent_budget_excludes_code_and_never_divides_by_a_deficit(ledger):
    gate, data = ledger
    candidate = data["arms"][-1]
    budget = gate.agent_budget(candidate)
    assert budget["agent_total_budget_s"] == pytest.approx(64 / 30)
    assert budget["agent_prefill_budget_s"] == pytest.approx(
        0.46849, abs=0.0001
    )
    assert budget["required_input_tok_s"] == pytest.approx(59132, abs=1)
    candidate["cases"][0]["calls"][2]["wall_s"] += 1
    budget = gate.agent_budget(candidate)
    assert budget["agent_prefill_budget_s"] < 0
    assert budget["required_input_tok_s"] is None
