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


def test_occupancy_never_counts_partial_batches_as_full(grading):
    from check_thin_occupancy import summarize

    groups = {"256/512/16": {"8": 256}, "128/512/16": {"4": 256}}
    row = summarize(groups, 256)
    assert row == dict(
        maps=1, small=1, issued16=4096, issued8=2048, useful=2048
    )
    with pytest.raises(ValueError, match="route counts"):
        summarize({"256/512/16": {"9": 256}}, 256)
    with pytest.raises(ValueError, match="No complete"):
        summarize({"128/512/16": {"4": 256}}, 256)


def test_probe_pairs_only_one_switch(grading):
    from grade_thin_probe import QUANTS, analyze

    data = dict(
        schema="evoninfer.thin.probe.v1",
        masks=["base", *range(8)],
        shapes=[
            dict(
                type=q,
                k=k,
                channels=1048576 // k,
                bitwise=True,
                gpu_us=[[100] * 18]
                + [[120 if mask & 2 else 100] * 18 for mask in range(8)],
            )
            for q in QUANTS
            for k in (512, 2048)
        ],
    )
    effects, arms = analyze(data)
    assert (
        effects["lookahead"]["costly"] and effects["lookahead"]["slower"] == 48
    )
    assert effects["static"]["delta"] == effects["tail"]["delta"] == 0
    assert not any(arm["advance"] for arm in arms)
    data["shapes"][0]["gpu_us"][-1].pop()
    with pytest.raises(ValueError, match="invalid GPU"):
        analyze(data)


def test_iq2_screen_compares_only_reference_modules(grading):
    wide = grading.grade(attempt("qwen-thin-tail-screen"))
    assert [r["screen_pass"] for r in wide] == [False, False, False, True]
    assert wide[-1]["control_width"] == 256
    assert wide[-1]["width"] == 2048
    assert wide[-1]["variant"] == "base"


def test_independent_switches(grading):
    import grade_thin_probe as probe

    effects, arms = probe.grade(attempt("qwen-thin-factorial"))
    assert effects["tail"]["slower"] == 48
    assert effects["tail"]["costly"]
    assert not any(arm["advance"] for arm in arms)


def test_reversed_iq2_and_store_diagnosis(grading):
    from grade_thin_probe import grade

    (result,) = grading.grade(attempt("qwen-thin-iq2-reverse"))
    assert (result["control_width"], result["width"]) == (256, 2048)
    assert result["screen_pass"]
    effects, arms = grade(attempt("qwen-thin-stores"))
    assert effects["store"]["costly"] and effects["store"]["slower"] == 48
    assert not any(arm["advance"] for arm in arms)


def test_occupancy_ledger(grading):
    from check_thin_occupancy import grade

    run = STUDIES / "qwen-thin-occupancy/attempts/20261218T060314Z-63bc68b7"
    rows = grade(run)
    assert [r["maps"] for r in rows] == [6084, 12519, 1404]
    assert all(r["issued16"] > r["issued8"] > r["useful"] for r in rows)


def test_identical_store_sets(grading):
    from grade_thin_probe import grade

    effects, arms = grade(attempt("qwen-thin-unroll"))
    assert effects["store"]["slower"] == 48
    assert effects["store"]["costly"]
    assert not any(arm["advance"] for arm in arms)
