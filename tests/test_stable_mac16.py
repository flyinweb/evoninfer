"""Protect the steady-service cold-request definition and matrix probe."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/performance/experiments"


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_stable_mac16

    return check_stable_mac16


def test_matrix_precision_and_order(checker):
    import measure_mma_kv as probe

    (path,) = (STUDIES / "mac16-mma-kv/attempts").iterdir()
    record = checker.load(path / "cases.json")
    assert probe.grade(record["lines"]) == record["report"]
    assert all(v["shape_pass"] for v in record["report"].values())
    for i, value in [
        (0, "1"),
        (3, "nan"),
        (4, "0.000021"),
        (5, "0.001"),
        (7, "false"),
        (8, "false"),
    ]:
        lines = record["lines"].copy()
        fields = lines[1].split()
        fields[i] = value
        lines[1] = " ".join(fields)
        with pytest.raises(ValueError):
            probe.grade(lines)


@pytest.mark.parametrize(
    "fault", ["reuse", "same", "incomplete", "wrong-owner", "order", "load"]
)
def test_primer_is_independent(checker, fault):
    warm = checker.primer()
    assert warm["user"] == "long-primer" and "tools" not in warm
    row = dict(
        input_sha256=checker.fingerprint(warm),
        done=True,
        finish="stop",
        text="READY",
        prompt=27841,
        output=2,
        cached=0,
        parts=[],
        wall_s=51,
        prefill_s=50,
        reserve=4096,
    )
    first = dict(input_sha256="another", cached=0)
    data = dict(
        ready_s=100,
        primer_finished=10,
        primer=row,
        cold=[dict(request_started=i, calls=[first]) for i in (11, 12)],
    )
    checker.validate_primer(data)
    if fault == "reuse":
        first["cached"] = 1
    elif fault == "same":
        first["input_sha256"] = row["input_sha256"]
    elif fault == "incomplete":
        row["done"] = False
    elif fault == "wrong-owner":
        row["input_sha256"] = checker.fingerprint(dict(warm, user="long-agent"))
    elif fault == "order":
        data["primer_finished"] = 13
    else:
        row["cached"] = 1
    with pytest.raises(ValueError):
        checker.validate_primer(data)
