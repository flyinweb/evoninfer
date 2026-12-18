"""Keep the exploratory Metal screens reproducible without requiring a GPU."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/performance/experiments"


@pytest.fixture
def grading(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import grade_thin_metal

    return grade_thin_metal


def test_row_occupancy(grading):
    import measure_thin_metal as trial

    raw = trial.RECORD.pack(256, 8, 512, 1, *([8] * 256))
    assert trial.histogram(raw * 2) == {"256/512/1": {8: 512}}
    for invalid in (
        b"",
        raw[:-1],
        raw + b"x",
        raw.replace(raw[:4], bytes(4), 1),
    ):
        with pytest.raises(ValueError):
            trial.histogram(invalid)
    with pytest.raises(ValueError, match="Incomplete route map"):
        trial.histogram(trial.RECORD.pack(256, 8, 512, 1, *([7] * 256)))


def attempt(name):
    (folder,) = (STUDIES / name / "attempts").iterdir()
    return folder


def load_pair():
    folder = attempt("qwen-thin-scatter-ab")
    data = json.loads((folder / "cases.json").read_text())
    receipt = json.loads((folder / "receipt.json").read_text())
    return data, receipt["inputs_sha256"]


def test_recorded_scatter(grading):
    rows = grading.grade(attempt("qwen-thin-scatter-ab"))
    assert [(r["tier"], r["width"]) for r in rows] == list(grading.PROFILES)
    assert not rows[0]["screen_pass"]


@pytest.mark.parametrize(
    "problem",
    [
        "warm",
        "missing",
        "module",
        "order",
        "trace",
        "guard",
        "batch",
        "wrong case",
    ],
)
def test_reject_mixed_or_incomplete_measurements(grading, problem):
    data, hashes = load_pair()
    arm = data["arms"][1]
    case = arm["cases"][0]
    if problem == "warm":
        case["calls"][0]["cached"] = 1
    elif problem == "missing":
        data["arms"].pop()
    elif problem == "module":
        arm["module_sha256"] = hashes["libggml-metal.so"]
    elif problem == "order":
        data["arms"].reverse()
    elif problem == "trace":
        case["histogram"] = {}
    elif problem == "guard":
        arm["guard"]["blocked"] = True
    elif problem == "batch":
        arm["startup"]["active"]["prompt_microbatch"] = 128
    elif problem == "wrong case":
        case["calls"][0]["input_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        grading.compare(data, hashes, "scatter", "ab")


def test_one_regressed_task_vetoes_a_faster_total(grading):
    data, hashes = load_pair()
    a, b = data["arms"][:2]
    for index, factor in enumerate((0.7, 1.001)):
        first = b["cases"][index]["calls"][0]
        first["prefill_s"] = a["cases"][index]["calls"][0]["prefill_s"] * factor
        first["wall_s"] = first["prefill_s"] + 1
        first["first_visible_s"] = first["prefill_s"] + 0.5
    result = grading.compare(data, hashes, "scatter", "ab")[0]
    assert result["prefill_reduction"] > 0.03 and result["wall_reduction"] > 0
    assert not result["screen_pass"]
