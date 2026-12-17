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
