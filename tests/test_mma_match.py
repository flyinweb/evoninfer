"""Replay the independent capture contract without making model requests."""

import copy
from pathlib import Path

import pytest


@pytest.fixture
def match(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_mma_match

    return check_mma_match


@pytest.fixture
def data(match):
    study = match.ROOT / "docs/performance/experiments/mac16-core-mma"
    return match.load(next(study.glob("attempts/*/cases.json")))


def test_historical_gap_is_not_filled(match, data):
    match.grade_capture(data)
    original = match.load(match.REFERENCE / "cases.json")
    gaps = match.trace_comparison(original, data)
    assert len(gaps["stream_unavailable"]) == 6
    assert not gaps["field_mismatches"]
    with pytest.raises(KeyError):
        match.grade_capture(original)


@pytest.mark.parametrize(
    "step,field,value",
    [
        (0, "text", None),
        (0, "done", False),
        (0, "tool", "other"),
        (0, "arguments", {"ticket": True}),
        (1, "input_sha256", "wrong"),
        (1, "text", '{"status":"failed"}'),
        (2, "input_sha256", "wrong"),
        (2, "parts", [{}]),
        (2, "text", "corrected answer"),
    ],
)
def test_incomplete_or_rewritten_capture_is_rejected(
    match, data, step, field, value
):
    data["cold"][0]["calls"][step][field] = value
    with pytest.raises(ValueError):
        match.grade_capture(data)


def test_reject_duplicate_argument_or_unbound_id(match, data):
    part = data["cold"][0]["calls"][0]["parts"][0]
    part["id"] = "another-id"
    with pytest.raises(ValueError, match="Unbound tool receipt"):
        match.grade_capture(data)
    part["function"]["arguments"] = '{"ticket":"other","ticket":"CI-94217"}'
    with pytest.raises(ValueError, match="Duplicate"):
        match.grade_capture(data)


def test_argument_whitespace_survives_comparison(match, data):
    changed = copy.deepcopy(data)
    changed["cold"][0]["calls"][0]["parts"][0]["function"]["arguments"] += " "
    diff = match.trace_comparison(data, changed)
    assert diff["stream_mismatches"] == ["cold/agent/action"]
    assert diff["field_mismatches"] == []


def test_reference_only_cannot_pass(match, data, monkeypatch):
    receipt = match.load(
        next(
            (match.ROOT / "docs/performance/experiments/mac16-core-mma").glob(
                "attempts/*/receipt.json"
            )
        )
    )
    for case in data["warm"] + data["cold"]:
        for row in case["calls"]:
            row["wire_text"] = row["text"]
    speed = match.grade_execution(data, receipt)
    monkeypatch.setattr(
        match, "read_arm", lambda path, control: (data, receipt, speed)
    )
    path = Path("example")
    result = match.compare([path])
    assert not result["capture_complete"]
    assert not result["measured_checks_pass"]
    assert not result["untrimmed_stream_verified"]
    assert not result["product_qualified"]
    with pytest.raises(ValueError, match="Reused"):
        match.compare([path, path])


def test_canonical_open_paths_and_missing_shard(match, tmp_path):
    from measure_mma_reference import mapped

    first, second, link = (tmp_path / name for name in ("a", "b", "c"))
    first.touch()
    second.touch()
    link.symlink_to(second)
    rows = ["n" + str(p.resolve()) for p in (first, second)]
    assert mapped(rows, (first, link))
    assert not mapped(rows[:1], (first, link))
    assert not mapped(rows, (second, link))
    second.unlink()
    with pytest.raises(FileNotFoundError):
        mapped(rows, (first, link))


def test_stream_observation_retains_whitespace_and_restores_reader(match):
    import httpx
    from measure_mma_stream import capture

    original = httpx.Response.iter_lines
    row = {}

    def ask(client, body, row):
        response = httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"content":" A"}}]}\ndata: {"choices":[{"delta":{"content":"B "}}]}\ndata: [DONE]\n',
        )
        assert len(list(response.iter_lines())) == 3
        return "AB", []

    assert capture(ask)(None, None, row) == ("AB", [])
    assert row["wire_text"] == " AB "
    assert httpx.Response.iter_lines is original


def test_replay_three_separate_service_captures(match):
    studies = match.ROOT / "docs/performance/experiments"
    ref = studies / "mac16-stream-reference/attempts/20261219T224414Z-2e2f29a6"
    guarded = studies / "mac16-stream-guarded"
    paths = [
        ref,
        guarded / "attempts/20261219T225009Z-2654783a",
        guarded / "attempts/20261219T225541Z-2c333767",
    ]
    assert match.compare(paths[:1]) == match.load(ref.parents[1] / "audit.json")
    report = match.compare(paths)
    assert report == match.load(guarded / "audit.json")
    assert report["measured_checks_pass"]
    assert report["untrimmed_stream_verified"]
    assert not report["product_qualified"]
    for arm in report["arms"][1:]:
        assert arm["cold"]["agent"]["seconds"] < 40
        assert arm["cold"]["code"]["seconds"] > 40
        assert not arm["under_40s"]
    with pytest.raises(ValueError, match="Reused or overlapping"):
        match.compare([ref, paths[2], paths[1]])


def test_untrimmed_parity_cannot_be_recovered_by_stripping(match, monkeypatch):
    studies = match.ROOT / "docs/performance/experiments"
    paths = [
        studies / "mac16-stream-reference/attempts/20261219T224414Z-2e2f29a6",
        studies / "mac16-stream-guarded/attempts/20261219T225009Z-2654783a",
        studies / "mac16-stream-guarded/attempts/20261219T225541Z-2c333767",
    ]
    read = match.read_arm

    def mutated(path, control):
        data, receipt, speed = read(path, control)
        if path == paths[-1]:
            data["cold"][0]["calls"][1]["wire_text"] += " "
        return data, receipt, speed

    monkeypatch.setattr(match, "read_arm", mutated)
    report = match.compare(paths)
    assert not report["measured_checks_pass"]
    assert not report["untrimmed_stream_verified"]
    assert report["arms"][-1]["fresh_comparison"][
        "content_byte_mismatches"
    ] == ["cold/agent/receipt"]
