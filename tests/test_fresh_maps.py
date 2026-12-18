"""Regression checks for the private model mapping experiment."""

import json
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRESH = runpy.run_path(str(ROOT / "scripts/fresh_maps.py"))


@pytest.mark.skipif(
    sys.platform != "darwin", reason="Darwin clonefile and mincore"
)
def test_clones_are_separate_and_cleaned_up_on_failure(tmp_path):
    original = tmp_path / "shard"
    original.write_bytes(b"before" * 8192)
    files = [original]
    verified = {original: FRESH["file_identity"](original)}
    with pytest.raises(RuntimeError, match="aborted"):
        with FRESH["fresh_maps"](files, verified) as clones:
            copy = clones[0]
            assert not copy.samefile(original)
            sample = FRESH["residency"](clones)
            assert 0 <= sample["resident"] <= sample["pages"]
            assert copy.read_bytes() == original.read_bytes()
            copy.write_bytes(b"after")
            raise RuntimeError("aborted")
    assert not copy.exists()
    assert original.read_bytes() == b"before" * 8192
    original.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed"):
        with FRESH["fresh_maps"](files, verified):
            pytest.fail("Modified shard reached the reader")


@pytest.mark.parametrize(
    "field", ["fingerprint", "hot", "answer_sha256", "cached"]
)
def test_route_mismatch_rejects_a_correct_looking_run(field):
    study = runpy.run_path(str(ROOT / "scripts/measure_paged_agent.py"))
    rows = [
        dict(
            seed=104,
            arm=arm,
            experts=dict(steps=1, lookups=320, hot=42, fingerprint=33),
            calls=[dict(input_sha256="abc", answer_sha256="def", cached=12)],
        )
        for arm in ("mapped-hot", "mapped-routes", "prefill-512")
    ]
    study["check_route_parity"](rows)
    if field in rows[1]["experts"]:
        rows[1]["experts"][field] += 1
    else:
        rows[0]["calls"][0][field] = "different"
    with pytest.raises(ValueError, match="mismatch"):
        study["check_route_parity"](rows)


def test_fixture_replay_fixes_only_the_correlation_id():
    study = runpy.run_path(str(ROOT / "scripts/measure_paged_agent.py"))

    def replay(issued_id, ticket="Q-104"):
        original = dict(
            id=issued_id,
            function=dict(
                name="read_ci_run", arguments=json.dumps(dict(ticket=ticket))
            ),
        )

        def turn(step, messages, tools):
            if step == "lookup":
                return dict(role="assistant", tool_calls=[original])
            if step == "receipt":
                assert (
                    messages[-1]["tool_call_id"]
                    == messages[-2]["tool_calls"][0]["id"]
                )
                return dict(role="assistant", content=messages[-1]["content"])
            return dict(content=json.loads(messages[-2]["content"])["receipt"])

        verdict = {}
        history, _ = study["run_ticket"](turn, verdict, 104, 0, "passed")
        assert all(verdict.values()) and original["id"] == issued_id
        return history

    assert replay("abc") == replay("xyz")
    with pytest.raises(ValueError, match="Missing tool"):
        replay("")
    with pytest.raises(ValueError, match="Wrong tool"):
        replay("abc", "Q-999")


def test_admission_audit_rejects_warm_inputs_and_slow_scans(tmp_path):
    audit = runpy.run_path(str(ROOT / "scripts/check_expert_admission.py"))
    study = ROOT / "docs/performance/experiments/qwen-sampled-maps-tools"
    review = json.loads((study / "review.json").read_text())
    cases = next(
        ROOT / name
        for name in review["evidence"]
        if json.loads((ROOT / name).with_name("receipt.json").read_text())[
            "status"
        ]
        == "complete"
    )
    assert set(audit["audit"](cases)) == {104, 209}
    order = json.loads(cases.read_text())["arms"][:3]
    order[0]["file_pages_before"]["resident"] = 1
    with pytest.raises(ValueError, match="residency"):
        audit["check_order"](order, 104)
    order[0]["file_pages_before"]["resident"] = 0
    order[-1]["admission"]["us"] = 50000
    with pytest.raises(ValueError, match="time gate"):
        audit["check_order"](order, 104)
    altered = tmp_path / "cases.json"
    altered.write_bytes(cases.read_bytes() + b" ")
    altered.with_name("receipt.json").write_bytes(
        cases.with_name("receipt.json").read_bytes()
    )
    with pytest.raises(ValueError, match="modified"):
        audit["audit"](altered)
