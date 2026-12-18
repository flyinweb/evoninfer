"""Guard Mac selection, actual resource boundaries and paired tool scoring."""

from pathlib import Path

import pytest

from evoninfer import mac_profiles, paged_model

GIB = 1 << 30


def test_all_catalog_rows_use_the_work_selector():
    rows = list(mac_profiles.profiles())
    assert len(rows) == len({(r["chip"], r["ram"]) for r in rows}) == 55
    assert len({r["chip"] for r in rows}) == 20
    for row in rows:
        size = row["ram"]
        assert row["budget"] == size * 0.75
        assert row["context"] == (
            65536 if size >= 96 else 32768 if size >= 64 else 16384
        )
        assert row["profile"] == (
            "q4-draft"
            if size >= 64
            else "q4"
            if size >= 48
            else "iq2"
            if size >= 32
            else "iq1"
        )
        assert row["reference"].startswith("https://")
        assert ("Splash" in row["engine"]) == (size < 48)
        assert row["family"] in range(7, 12)


@pytest.mark.parametrize(
    ("chip", "size", "family", "cpu", "listed"),
    [
        ("M1", 16, 7, "Dot product", True),
        ("M2 Max", 96, 8, "INT8 matrix", True),
        ("M3", 32, 9, "INT8 matrix", False),
        ("M4", 16, 9, "SME if available", True),
        ("M5 Ultra", 256, 10, "SME if available", True),
        ("M6", 24, 11, "SME if available", True),
        ("M99 Pro", 32, None, "Automatic", False),
    ],
)
def test_device_metadata_never_enables_unsupported_instructions(
    chip, size, family, cpu, listed
):
    host = dict(chip="Apple " + chip, ram_bytes=size * GIB)
    assert mac_profiles.chip_info(host) == dict(
        chip=chip, family=family, cpu=cpu, listed=listed
    )


def test_custom_limits_and_unavailable_readers():
    def select(size, cap, limit=0, cores=12, **options):
        host = dict(
            chip="Apple M2 Max",
            arch="arm64",
            os="macOS 26",
            gpu_cores=cores,
            ram_bytes=size * GIB,
        )
        return mac_profiles.recommend(
            host,
            cap * GIB,
            metal_limit=limit * GIB,
            **(dict(native=True, paged=True, sparse=True) | options),
        )

    assert select(16, 13) is None
    assert select(16, 11) is None
    assert select(16, 12, cores=0)["engine"] == "CPU"
    assert select(16, 12, paged=False) is None
    assert select(32, 24, sparse=False)["variant"] == paged_model.VARIANT
    assert select(32, 16)["id"] == "iq1"
    assert select(64, 24) is None
    assert select(96, 72, 36)["context"] == 16384
    assert not select(48, 44)["draft"]
    for size in (64, 96):
        for cap, metal in ((47, 0), (48, 47)):
            assert not select(size, cap, metal)["draft"]
            assert select(size, cap, metal)["context"] == 16384
        plan = select(size, 48)
        assert plan["draft"] and plan["context"] == 32768
    assert select(96, 72, 48)["draft"]
    assert select(96, 72, 48)["context"] == 32768
    assert select(96, 72, 71)["context"] == 32768
    assert select(96, 72, 72)["draft"]
    assert select(96, 72, native=False) is None


def test_tool_grade_checks_order_types_and_omissions(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    from measure_mac_tools import grade

    expected = {
        "work.run": {"n": [1], "options": [["a", "b"]], "dry": ["", True]}
    }
    args = dict(n=1, options=["a", "b"])
    assert grade([], expected) == "call-count"
    assert grade([("1", "work_run", args)], expected) == "pass"
    assert (
        grade([("1", "work_run", args | dict(dry=1))], expected)
        == "argument-value"
    )
    assert (
        grade([("1", "work_run", args | dict(n=True))], expected)
        == "argument-value"
    )
    assert (
        grade([("1", "work_run", args | dict(options=["b", "a"]))], expected)
        == "argument-value"
    )
    assert (
        grade([("1", "work_run", args | dict(t=1))], expected)
        == "extra-argument"
    )
    assert grade([("1", "work_run", {})], expected) == "missing-argument"
    assert grade([("1", "run", args)], expected) == "function"


def test_each_physical_run_only_needs_the_selected_weights(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac_matrix as study

    for row in mac_profiles.profiles():
        host = dict(
            arch="arm64",
            os="macOS 26",
            chip="Apple " + row["chip"],
            gpu_cores=10,
            ram_bytes=row["ram"] * GIB,
        )
        plan = study.device_plan(host)
        assert list(plan) == [row["profile"]]
        tier, variant, draft, context = plan[row["profile"]]
        assert tier == row["ram"] and context == row["context"]
        assert list(study._models(plan)) == (
            [variant]
            if tier < 48
            else ["target", "draft"]
            if draft
            else ["target"]
        )
    for invalid in [
        dict(chip="Apple M99"),
        dict(gpu_cores=None),
        dict(ram_bytes=8 * GIB),
    ]:
        with pytest.raises(ValueError):
            study.device_plan(host | invalid)


def test_website_policy_and_design_match_the_implemented_selector(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import export_mac_matrix

    export_mac_matrix.export(root / "website")
