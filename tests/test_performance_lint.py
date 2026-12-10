"""Exercise the release gate with paired failures, stale evidence and a holdout."""

import json
import math
from pathlib import Path

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import performance_lint

    return performance_lint


@pytest.fixture
def evidence(gate):
    peers = json.loads(gate.PEERS.read_text())
    rows = []
    for n, seed in enumerate(gate.SEEDS):
        pair = dict(
            seed=seed,
            order=["stock", "fused"] if n % 2 == 0 else ["fused", "stock"],
            stock_reused=False,
        )
        for name, seconds in (("stock", 24.0), ("fused", 12.0)):
            cases = [
                dict(
                    index=i,
                    input_sha256=gate.ticket_case(seed, i, 160)[-1],
                    passed=True,
                    wall_s=seconds / 2,
                    failure=None,
                )
                for i in range(8)
            ]
            pair[name] = dict(
                seed=seed,
                jobs=8,
                clients=4,
                reference_lines=160,
                passed=8,
                wall_s=seconds,
                cases=cases,
            )
        rows.append(pair)
    return dict(
        protocol=dict(gate.PROTOCOL),
        source_sha256="current",
        profile="default",
        hardware=dict(
            chip="Apple M2 Max", gpu_cores=38, ram_bytes=96 << 30, arch="arm64"
        ),
        stock_sha256=peers["arms"]["nano77cache"]["native_sha256"],
        native_sha256="11" * 32,
        fusion_sha256="22" * 32,
        weights_sha256=gate.locked_weight_digest(),
        trials=rows,
        warmups=[
            dict(seed=row["seed"], arm=arm, passed=True)
            for row in rows
            for arm in row["order"]
        ],
    ), peers


def test_matched_runs_pass_and_pool_elapsed_time(gate, evidence):
    report, peers = evidence
    groups = gate.evaluate(report, peers, "current")
    assert all(
        not group["failures"] and group["passed"] == 32 for group in groups
    )
    assert groups[0]["required_correct_min"] == pytest.approx(
        1.4 * peers["arms"]["nano77cache"]["correct_per_minute"]
    )
    assert groups[1]["candidate_correct_min"] == 40


def test_holdout_regression_cannot_hide_in_development_or_aggregate(
    gate, evidence
):
    report, peers = evidence
    arm = report["trials"][-1]["fused"]
    arm["cases"][0].update(passed=False, failure="Incorrect tool response")
    arm["passed"] -= 1
    groups = gate.evaluate(report, peers, "current")
    assert not groups[0]["failures"] and groups[1]["failures"] == [
        "correctness"
    ]
    assert groups[1]["lost"] == ["28301/0"]


@pytest.mark.parametrize(
    "mutation",
    [
        "absent",
        "seed",
        "fingerprint",
        "count",
        "scope",
        "stale",
        "nonfinite",
        "control",
        "order",
        "reused",
        "hardware",
    ],
)
def test_missing_stale_or_incomparable_measurements_are_rejected(
    gate, evidence, mutation
):
    report, peers = evidence
    pair = report["trials"][0]
    if mutation == "absent":
        report["trials"].pop()
    if mutation == "seed":
        report["trials"][-1] = pair
    if mutation == "fingerprint":
        pair["fused"]["cases"][0]["input_sha256"] = "a" * 64
    if mutation == "count":
        pair["stock"]["jobs"] = 7
    if mutation == "scope":
        report["protocol"]["stock_cache"] = "disabled"
    if mutation == "stale":
        report["source_sha256"] = "old"
    if mutation == "nonfinite":
        pair["fused"]["wall_s"] = math.nan
    if mutation == "control":
        report["stock_sha256"] = "11" * 32
    if mutation == "order":
        pair["order"].reverse()
    if mutation == "reused":
        pair["stock_reused"] = True
    if mutation == "hardware":
        report["hardware"]["gpu_cores"] = 32
    with pytest.raises(ValueError):
        gate.evaluate(report, peers, "current")


def test_cli_blocks_a_slow_but_correct_profile_and_missing_evidence(
    gate, evidence, monkeypatch, tmp_path
):
    report, _ = evidence
    for trial in report["trials"]:
        arm = trial["fused"]
        arm["wall_s"] = 40
        for case in arm["cases"]:
            case["wall_s"] = 20
    monkeypatch.setattr(gate, "source_digest", lambda: "current")
    path = tmp_path / "evidence.json"
    assert gate.main(["--evidence", str(path)]) == 2
    path.write_text(json.dumps(report))
    assert gate.main(["--evidence", str(path)]) == 1


def test_failed_warmup_blocks_promotion_and_missing_warmup_blocks_evidence(
    gate, evidence
):
    report, peers = evidence
    report["warmups"][-1]["passed"] = False
    first, second = gate.evaluate(report, peers, "current")
    assert not first["failures"] and second["failures"] == ["warmup"]
    report["warmups"].pop()
    with pytest.raises(ValueError, match="warmup"):
        gate.evaluate(report, peers, "current")
