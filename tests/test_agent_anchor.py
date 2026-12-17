"""Keep the low-memory agent checkpoint study reproducible without loading a model."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/mac16-agent-anchor"
ATTEMPT = STUDY / "attempts/20261217T080553Z-8c86e693"


def test_long_prefix_anchor_qualification():
    receipt = json.loads((ATTEMPT / "receipt.json").read_text())
    raw = (ATTEMPT / "cases.json").read_bytes()
    assert receipt["status"] == "complete"
    assert receipt["case_sha256"] == hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    assert data["variant"] == "GGUF UD-IQ1_S"
    assert data["budget_gib"] == 12
    rows = data["arms"]
    assert [(r["arm"], r["seed"]) for r in rows] == [
        ("agent-key", 104),
        ("anchor", 104),
        ("anchor", 209),
        ("agent-key", 209),
    ]
    for row in rows:
        assert row["passed"] and row["warmup_ok"] and row["isolated"]
        assert row["receipt_ok"] and row["followup_ok"]
        assert row["primer"] == {"receipt_ok": True, "followup_ok": True}
        assert row["microbatch"] == 512 and "Splash PLE 64 MiB" in row["kernel"]
        assert not row["memory"]["blocked"]
        assert 0 < row["memory"]["peak_bytes"] <= (12 << 30) - (256 << 20)
        calls = row["calls"]
        assert [c["step"] for c in calls] == [
            "warmup",
            "lookup",
            "receipt",
            "followup",
            "lookup",
            "receipt",
            "followup",
            "other_key",
        ]
        assert all(c["stream_exact"] and c["seconds"] > 0 for c in calls)
        assert [c["key"] for c in calls] == ["A"] * 7 + ["B"]
        assert calls[1]["cached"] == calls[-1]["cached"] == 0
        assert calls[4]["input_tokens"] >= 12000
        assert calls[4]["finish"] == calls[1]["finish"] == "tool_calls"
        assert calls[2]["answer_sha256"] != calls[5]["answer_sha256"]
        assert calls[-1]["input_sha256"] == calls[-2]["input_sha256"]
        assert calls[-1]["answer_sha256"] == calls[-2]["answer_sha256"]
        assert math.isclose(
            row["job_seconds"],
            sum(c["seconds"] for c in calls[4:7]),
            abs_tol=1e-5,
        )
    for control, candidate in [(rows[0], rows[1]), (rows[3], rows[2])]:
        for old, new in zip(control["calls"], candidate["calls"], strict=True):
            # Tools issue fresh opaque call IDs. Compare the original prompts
            # and every normalized result, including the new tool arguments.
            if old["step"] in {"warmup", "lookup"}:
                assert old["input_sha256"] == new["input_sha256"]
            assert old["answer_sha256"] == new["answer_sha256"]
        assert control["calls"][4]["cached"] == 0
        assert candidate["calls"][4]["cached"] >= 10000
        assert candidate["job_seconds"] <= 0.8 * control["job_seconds"]
