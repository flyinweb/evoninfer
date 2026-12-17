"""Separate real 16 GiB eligibility from the reference Mac's engine limit."""

import copy
from pathlib import Path

import pytest


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_32k_cold as gate
    import measure_32k_physical as physical

    data, _ = gate.reviewed("qwen-32k-cold-batch", "20261217T161234Z-6a492fcc")
    return physical, data


def test_rejects_guarded_reference_host(sample):
    physical, data = sample
    with pytest.raises(ValueError, match="physical 16 GiB"):
        physical.rates(data)


@pytest.fixture
def pair(sample):
    # Synthetic dimensions exercise the grader only. No measurement is written.
    physical, data = sample
    arm = data["arms"][-1]
    arm["simulated_ram"] = False
    second = copy.deepcopy(arm)
    second["startup"]["runtime_id"] = "another-runtime"
    return physical, dict(
        schema="evoninfer.physical-cold-32k.v1",
        host=arm["startup"]["hardware"],
        arms=[arm, second],
    )


def test_checks_each_agent_denominator(pair):
    physical, data = pair
    first, second = physical.rates(data)
    assert first == second
    assert first[0] == pytest.approx(1.34, abs=0.01)
    assert first[1] == pytest.approx(1.74, abs=0.01)


@pytest.mark.parametrize(
    "error", ["reused", "simulated", "cached", "grade", "incomplete"]
)
def test_requires_two_independent_full_launches(pair, error):
    physical, data = pair
    first, second = data["arms"]
    if error == "reused":
        second["startup"]["runtime_id"] = first["startup"]["runtime_id"]
    elif error == "simulated":
        second["simulated_ram"] = True
    elif error == "cached":
        second["cases"][0]["calls"][0]["cached"] = 1
    elif error == "grade":
        second["cases"][1]["calls"][2]["answer"] = "incorrect"
    else:
        data["arms"].pop()
    with pytest.raises(ValueError):
        physical.rates(data)


def test_code_cannot_lift_agent_above_the_threshold(sample):
    physical, _ = sample
    physical.qualify([(30, 20), (30, 20)])
    with pytest.raises(ValueError, match="Below"):
        physical.qualify([(51, 80), (29.9999, 80)])
    with pytest.raises(ValueError, match="Below"):
        physical.qualify([(42, 42)])
