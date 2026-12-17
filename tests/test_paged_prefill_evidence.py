"""Reject incomplete or mislabeled low-memory prefill measurements."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_paged_prefill import audit, score  # noqa: E402

STUDIES = ROOT / "docs/performance/experiments"
FRESH = STUDIES / "qwen-prefill-fresh/attempts/20261217T115616Z-363b1a58"


def test_process_cap_is_not_physical_memory():
    report = audit(FRESH)
    assert report["fresh_maps"]
    assert report["hardware"]["ram_bytes"] == 96 << 30
    assert not report["physical_16_gib_target"]
    assert not report["matched_target"]
    baseline = report["arms"]["prefill-512"]
    result = report["arms"]["prefix-tail"]
    assert result["tokens"] == baseline["tokens"] == 1502
    assert round(result["tok_s"], 2) == 26.98
    assert all(s["restored"] == 2213 for s in result["seeds"].values())


@pytest.mark.parametrize(
    "fault",
    ["missing", "hash", "key", "wall", "cold", "grade", "stream", "budget"],
)
def test_reject_invalid_crossover(fault):
    rows = json.loads((FRESH / "cases.json").read_text())["arms"]
    row = rows[1]
    if fault == "missing":
        row["calls"].pop(5)
    if fault == "hash":
        row["calls"][1]["answer_sha256"] = "0" * 64
    if fault == "key":
        row["calls"][-1]["cached"] = 1
    if fault == "wall":
        row["elapsed"] -= 5
    if fault == "cold":
        row["file_pages_before"]["resident"] = 4
    if fault == "grade":
        row["grades"][5]["receipt_ok"] = False
    if fault == "stream":
        row["calls"][2]["stream_exact"] = False
    if fault == "budget":
        row["memory"]["limit_bytes"] = 16 << 30
    with pytest.raises(ValueError):
        score(rows, ["prefill-512", "prefix-tail"], fresh=True)


def test_complete_repetition_exceeds_goal_only_on_the_reference_host():
    attempts = STUDIES / "qwen-prefill-tail/attempts"
    with pytest.raises(ValueError, match="untracked"):
        audit(attempts / "20261217T115246Z-dabca4a4")
    repeat = audit(attempts / "20261217T120356Z-4505649b")
    assert repeat["matched_target"] and not repeat["physical_16_gib_target"]
    assert round(repeat["arms"]["prefix-tail"]["tok_s"], 2) == 31.16
    cold = audit(
        STUDIES / "qwen-prefill-boundary/attempts/20261217T115900Z-db17f159"
    )
    assert cold["fresh_maps"] and not cold["matched_target"]
    assert round(cold["arms"]["prefix-tail"]["tok_s"], 2) == 28.84


def test_wrong_host_never_allocates_a_physical_attempt(monkeypatch):
    import check_paged_prefill

    from evoninfer import hardware

    mac = dict(
        chip="Apple M3",
        arch="arm64",
        os="macOS 26",
        gpu_cores=10,
        ram_bytes=16 << 30,
    )
    assert check_paged_prefill.physical_16(mac)
    monkeypatch.setattr(
        check_paged_prefill,
        "run",
        lambda *args: pytest.fail("Unexpected model launch"),
    )
    for change in (
        dict(ram_bytes=96 << 30),
        dict(gpu_cores=None),
        dict(chip="Virtual Machine"),
        dict(arch="x86_64"),
    ):
        monkeypatch.setattr(
            hardware, "identity", lambda change=change: dict(mac, **change)
        )
        with pytest.raises(ValueError, match="16 GiB"):
            check_paged_prefill.measure_physical()


def test_compact_repeats_include_the_first_cold_lookup():
    attempts = STUDIES / "qwen-prefill-compact/attempts"
    for name in ("20261217T120713Z-de99fcee", "20261217T121110Z-ced84d82"):
        report = audit(attempts / name)
        assert report["fresh_maps"] and report["matched_target"]
        assert not report["physical_16_gib_target"]
        result = report["arms"]["prefix-compact"]
        assert result["tokens"] == 1502
        assert all(
            seed["restored"] == 2213 for seed in result["seeds"].values()
        )
        rows = json.loads((attempts / name / "cases.json").read_text())["arms"]
        for row in rows:
            assert not any("file_pages_after" in c for c in row["calls"])
            if row["arm"] == "prefix-compact":
                assert row["compact"] == dict(joins=12, reused=10)
                assert row["calls"][0]["advised_bytes"] == 3 << 30
                assert row["system"]["pressure"] == "Normal"
