"""Guard AX-03 against pooling, recycled workers and invalid matched arms."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/mac16-stripe-crossover"


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_stripe_crossover as check

    (path,) = (STUDY / "attempts").iterdir()
    reference = ROOT / check.read_plan(STUDY)["inputs"]["prior_cases"]
    return (
        check,
        path,
        check.load(path / "cases.json")["arms"],
        check.load(path / "receipt.json"),
        check.load(reference),
    )


def test_replay(experiment):
    check, path, _, _, _ = experiment
    report = check.audit(path)
    assert report == check.load(STUDY / "audit.json")
    assert not report["product_qualified"]
    for pair, (control, trial) in zip(
        report["ratios"], [(0, 1), (3, 2)], strict=True
    ):
        for kind in ("agent", "code"):
            a = report["arms"][control]["cold"][kind]
            b = report["arms"][trial]["cold"][kind]
            assert pair[kind]["prefill_s"] == b["prefill_s"] / a["prefill_s"]
            assert b["output_per_s"] == b["tokens"] / b["wall_s"]


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "alias",
        "dispatch",
        "load",
        "pressure",
        "overlap",
        "elapsed",
        "module",
        "batch",
        "cached",
        "truncated",
        "receipt",
        "missing-arm",
    ],
)
def test_bad_evidence(experiment, fault):
    check, _, arms, receipt, reference = experiment
    arm = arms[2]
    data = arm["trial"]
    if fault == "order":
        arms.reverse()
        arms[0], arms[1] = arms[1], arms[0]
    elif fault == "alias":
        data["startup"]["id"] = arms[1]["trial"]["startup"]["id"]
    elif fault == "dispatch":
        data["sparse_dispatch"][0] = 1024
    elif fault == "load":
        arm["cpu"]["host_busy_fraction"] = 0.61
    elif fault == "pressure":
        data["guard"]["blocked"] = True
    elif fault == "overlap":
        arm["started"] = arms[1]["started"]
    elif fault == "elapsed":
        arm["cpu"]["wall_s"] = 1
    elif fault == "module":
        data["metal_sha256"] = receipt["inputs_sha256"]["stock"]
    elif fault == "batch":
        data["width"] = 4096
    elif fault == "cached":
        data["cold"][0]["calls"][0]["cached"] = 1
    elif fault == "truncated":
        data["warm"][1]["calls"][-1]["finish"] = "length"
    elif fault == "receipt":
        data["warm"][1]["calls"][1]["text"] = "{}"
    else:
        arms.pop()
    with pytest.raises(ValueError):
        check.grade(arms, receipt, reference)


def test_each_direction_is_required(experiment, monkeypatch):
    check, _, arms, receipt, reference = experiment
    original = check.grade_execution

    def simulate(data, receipt):
        result = original(data, receipt)
        for row in result["cold"].values():
            for metric in ("prefill_s", "first_s", "wall_s"):
                row[metric] = 30 if "sparse_dispatch" in data else 40
        result["warm_pass"] = True
        return result

    monkeypatch.setattr(check, "grade_execution", simulate)
    assert check.grade(arms, receipt, reference)["kernel_screen"]

    def regression(data, receipt):
        result = simulate(data, receipt)
        if data is arms[2]["trial"]:
            result["cold"]["code"]["prefill_s"] = 39.21
        return result

    monkeypatch.setattr(check, "grade_execution", regression)
    assert not check.grade(arms, receipt, reference)["kernel_screen"]
