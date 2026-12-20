"""AX-04/05. Replay reader loss and distinguish client and service errors."""

from pathlib import Path

import pytest

from evoninfer.http import RequestError


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_guarded_exit

    return check_guarded_exit


@pytest.mark.parametrize(
    "status, expected",
    [
        (400, "invalid_request"),
        (422, "invalid_request"),
        (500, "server_error"),
        (502, "server_error"),
        (503, "server_error"),
    ],
)
def test_default_error_attribution(status, expected):
    assert RequestError("failure", status).code == expected
    assert (
        RequestError("failure", status, "specific_reason").code
        == "specific_reason"
    )


def control(gate):
    return (
        gate.ROOT
        / "docs/performance/experiments/mac16-guarded-exit/attempts/20261220T000745Z-dcd4d6d6"
    )


def test_historical_codes_cannot_qualify(gate):
    path = control(gate)
    assert gate.audit(path) == gate.load(path.parents[1] / "audit.json")
    result = gate.grade(gate.load(path / "cases.json"))
    assert not result["exit_gate_pass"]
    assert [e["index"] for e in result["failures"]] == [0, 4]


@pytest.mark.parametrize(
    "key,value",
    [
        ("executions", 2),
        ("streams", 0),
        ("content_seen", False),
        ("exit_code", 0),
    ],
)
def test_real_exit_without_replay(gate, key, value):
    data = gate.load(control(gate) / "cases.json")
    data["rows"][0]["trace"][key] = value
    with pytest.raises(ValueError, match="lifecycle"):
        gate.grade(data)


@pytest.mark.parametrize("index", [2, 6])
def test_stream_error_cannot_leak_content_or_success(gate, index):
    data = gate.load(control(gate) / "cases.json")
    row = data["rows"][index]
    for extra in (
        'data: {"content":"partial"}',
        "event: response.completed",
        "event: error",
    ):
        with pytest.raises(ValueError):
            gate.interrupted(
                dict(row, wire=extra + "\n\n" + row["wire"]),
                *row["case"][:2],
                "server_error",
            )


def test_repaired_reader_exit_matrix(gate):
    directory = (
        gate.ROOT / "docs/performance/experiments/mac16-guarded-exit-code"
    )
    path = directory / "attempts/20261220T001024Z-931c6fc4"
    result = gate.audit(path)
    assert result == gate.load(directory / "audit.json")
    assert result["closed_errors"] == result["exact_recoveries"] == 4
    assert result["exit_gate_pass"] and not result["product_qualified"]


@pytest.mark.parametrize(
    "key,value", [("live", False), ("starts", 3), ("failures", 0)]
)
def test_replacement_accounting_cannot_be_skipped(gate, key, value):
    data = gate.load(control(gate) / "cases.json")
    data["rows"][1]["after"][key] = value
    with pytest.raises(ValueError, match="lifecycle"):
        gate.grade(data)


def test_replacement_preserves_memory_guard(gate):
    data = gate.load(control(gate) / "cases.json")
    data["rows"][3]["after"]["guard"]["peak_bytes"] = (12 << 30) + 1
    with pytest.raises(ValueError, match="memory guard"):
        gate.grade(data)
