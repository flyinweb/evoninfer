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


def test_read_ahead_decision_uses_end_to_end_latency():
    """Fewer synchronous row reads alone cannot justify a default change."""
    study = STUDY.parent / "mac16-ple-lookahead"
    attempt = study / "attempts/20261217T090114Z-9b3f4366"
    receipt = json.loads((attempt / "receipt.json").read_text())
    assert receipt["status"] == "complete"
    raw = (attempt / "cases.json").read_bytes()
    assert receipt["case_sha256"] == hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    assert data["budget_gib"] == 12 and data["variant"] == "GGUF UD-IQ1_S"
    rows = data["arms"]
    assert [(row["arm"], row["seed"]) for row in rows] == [
        ("prefill-512", 104),
        ("lookahead", 104),
        ("lookahead", 209),
        ("prefill-512", 209),
    ]
    controls, candidates = [rows[0], rows[3]], rows[1:3]
    for row in rows:
        assert row["passed"] and row["isolated"] and row["batch"] == 512
        assert 0 < row["memory"]["peak_bytes"] <= (12 << 30) - (512 << 20)
        assert row["ple"]["reads"] > 0 and row["ple"]["ns"] > 0
        calls = row["calls"]
        assert len(calls) == 9
        assert calls[4]["step"] == "lookup" and calls[4]["cached"] >= 10000
        assert calls[7]["step"] == "other_key" and calls[7]["cached"] == 0
        for call in calls:
            assert call["reused_prefix_tokens"] == call["cached"]
            assert (
                call["new_prefill_tokens"]
                == call["input_tokens"] - call["cached"]
            )

    for control, candidate in zip(controls, candidates, strict=True):
        assert "prefetch" not in control and candidate["prefetch"]["read"] > 0
        for a, b in zip(control["calls"], candidate["calls"], strict=True):
            assert a["step"] == b["step"]
            assert a["answer_sha256"] == b["answer_sha256"]
            if a["step"] == "lookup":
                assert a["input_sha256"] == b["input_sha256"]

    for key in ("ns", "reads"):
        assert sum(r["ple"][key] for r in candidates) <= 0.75 * sum(
            r["ple"][key] for r in controls
        )
    baseline, paired = [
        [row["calls"][1]["seconds"] for row in group]
        for group in (controls, candidates)
    ]
    default_eligible = (
        sum(paired) <= 0.95 * sum(baseline)
        and all(a < b for a, b in zip(paired, baseline, strict=True))
        and sum(r["job_seconds"] for r in candidates)
        <= 1.1 * sum(r["job_seconds"] for r in controls)
    )
    assert not default_eligible
    assert (
        json.loads((study / "review.json").read_text())["decision"]
        == "retain-observation"
    )
