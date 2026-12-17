"""Regression checks for the private model mapping experiment."""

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
