"""Check a running-service profile without downloading private model files."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

STUDIES = Path(__file__).resolve().parents[1] / "docs/performance/experiments"


@pytest.fixture
def targets(monkeypatch):
    """Import the local gate without installing command modules."""
    monkeypatch.syspath_prepend(str(STUDIES.parents[2] / "scripts"))
    import check_mac16_targets

    return check_mac16_targets


def test_paired_probe_exact(targets):
    """Reject even a one-bit difference in the aligned-load probe."""
    import measure_mma_pairs as pairs

    (path,) = (STUDIES / "mac16-mma-pairs/attempts").iterdir()
    data = targets.load(path / "cases.json")
    assert pairs.grade(data["lines"]) == data["report"]
    lines = data["lines"].copy()
    fields = lines[1].split()
    fields[6] = "1"
    lines[1] = " ".join(fields)
    with pytest.raises(ValueError):
        pairs.grade(lines)


@pytest.mark.parametrize("name", ["stock", "mma"])
def test_replay_provenance(targets, name):
    """Recompute all timings from the original two reader variants."""
    study = STUDIES / f"mac16-stable-{name}"
    (path,) = (study / "attempts").iterdir()
    report = targets.audit_stable(path)
    assert report == targets.load(study / "audit.json")
    assert report["preconditioned"] and "launch_pass" not in report
    assert report["matching_outputs"] == (name == "stock")


def test_combined(targets, monkeypatch, tmp_path):
    """Reject recycled processes, altered packs and any per-job miss."""
    study = STUDIES / "mac16-mma-profile"
    (path,) = (study / "attempts").iterdir()
    report = targets.load(study / "audit.json")
    monkeypatch.setattr(targets, "audit_profile", lambda _: report)
    result = targets.combined([path])
    assert not result["gates"]["independent_repeat"]
    with pytest.raises(ValueError, match="Duplicate process"):
        targets.combined([path, path])
    first = deepcopy(report)
    first.update(
        matching_outputs=True,
        host_busy=0.1,
        cohort_pass=True,
        raw_negative=dict(unwanted=[]),
        score=dict(attempted=200, correct=186),
        ratios={"agent": {"first_s": 0.9}, "code": {"first_s": 0.9}},
    )
    for c in first["cold"].values():
        c["first_s"] = 39.99
    for c in first["warm"].values():
        c.update(output=301, wall_s=10)
    second = deepcopy(first)
    second["cold"]["code"]["first_s"] = targets.COLD_LIMIT_S + 0.001
    second["warm"]["agent"]["output"] = 300
    second["score"]["correct"] = 185
    second["raw_negative"]["unwanted"] = ["unwanted"]
    second["matching_outputs"] = False
    second["host_busy"] = 0.61
    second["ratios"]["agent"]["first_s"] = 1
    receipt = targets.load(path / "receipt.json")
    raw = targets.load(path / "cases.json")
    receipt["case_sha256"] = "independent"
    raw["startup"]["id"] = "another"
    for file, values in [("receipt", receipt), ("cases", raw)]:
        (tmp_path / f"{file}.json").write_text(json.dumps(values))
    monkeypatch.setattr(
        targets, "audit_profile", lambda p: first if p == path else second
    )
    flags = targets.combined([path, tmp_path])["gates"]
    assert {k for k, v in flags.items() if v} == {
        "independent_repeat",
        "preconditioned",
    }
    receipt["inputs_sha256"]["pack"] = "changed"
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="changed profile"):
        targets.combined([path, tmp_path])
