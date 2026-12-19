"""A new high needs a recoverable benchmark and previously failed runs survive."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import perf_journal as journal  # noqa: E402


def git(root, *args):
    return subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            *args,
        ],
        text=True,
    ).strip()


@pytest.fixture
def lab(tmp_path):
    study = tmp_path / journal.STUDIES / "fixture"
    study.mkdir(parents=True)
    (tmp_path / "driver.py").write_text(
        "import pathlib, sys\npathlib.Path(sys.argv[2]).write_text('{}')\nsys.exit(int(sys.argv[1]))\n"
    )
    plan = dict.fromkeys(journal.FIELDS, "synthetic fixture")
    plan.update(
        origin="prospective",
        command=[sys.executable, "driver.py", "0", "{output}"],
        inputs={"driver": "driver.py"},
    )
    journal.save(study / "plan.json", plan)
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "-m", "Declare the fixture")
    return tmp_path, study


def review(root, study, raw):
    path = raw.relative_to(root).as_posix()
    data = dict.fromkeys(
        ("observation", "limits", "lesson", "next"), "fixture result"
    )
    data.update(
        decision="iterate",
        attempts={
            r.parent.name: journal.sha(r)
            for r in study.glob("attempts/*/receipt.json")
        },
        evidence={path: journal.sha(raw)},
        claims=[{"profile": "demo", "file": path}],
    )
    journal.save(study / "review.json", data)
    return ("synthetic fixture", "demo", path)


def test_public_claim_matches_workload_profile_bytes_and_review(lab):
    root, study = lab
    assert journal.run(root, study) == 0
    with pytest.raises(ValueError, match="Review the finished attempts"):
        journal.check(root)
    raw = next(study.glob("attempts/*/cases.json"))
    claim = review(root, study, raw)
    assert journal.check(root, [claim]) == {claim}
    with pytest.raises(ValueError, match="Missing reviewed"):
        journal.check(root, [(claim[0], "another profile", claim[2])])
    with pytest.raises(ValueError, match="every finished attempt"):
        data = journal.load(study / "review.json")
        data["attempts"] = {}
        journal.save(study / "review.json", data)
        journal.check(root, [claim])
    review(root, study, raw)
    raw.write_text('{"later":true}')
    with pytest.raises(ValueError, match="case file"):
        journal.check(root, [claim])


def test_result_without_before_measurement_provenance_fails(lab):
    root, study = lab
    raw = study / "historic.json"
    raw.write_text("{}")
    claim = review(root, study, raw)
    with pytest.raises(ValueError, match="successful attempt"):
        journal.check(root, [claim])
    plan = journal.load(study / "plan.json")
    plan.update(
        origin="reconstructed", missing_at_measurement="No run was recorded"
    )
    journal.save(study / "plan.json", plan)
    with pytest.raises(ValueError, match="contemporaneous"):
        journal.check(root, [claim])


def test_first_receipt_is_visible_atomically_and_finished_receipt_is_final(
    lab, monkeypatch
):
    root, study = lab
    original = journal.save
    finished = []

    def observing_save(path, value):
        if path.name == "receipt.json":
            if value["status"] == "running":
                journal.check(root)
            else:
                finished.append(value.copy())
        original(path, value)

    monkeypatch.setattr(journal, "save", observing_save)
    assert journal.run(root, study) == 0
    assert len(finished) == 1
    assert "conditions_after" in finished[0]


def test_failed_attempt_is_retained_and_cannot_be_rewritten(lab):
    root, study = lab
    plan = journal.load(study / "plan.json")
    plan["command"][2] = "7"
    journal.save(study / "plan.json", plan)
    assert journal.run(root, study) == journal.run(root, study) == 7
    raws = sorted(study.glob("attempts/*/cases.json"))
    assert len(raws) == 2
    for raw in raws:
        receipt = journal.load(raw.with_name("receipt.json"))
        assert (
            receipt["status"],
            receipt["exit_code"],
            receipt["case_sha256"],
        ) == ("failed", 7, journal.sha(raw))
    claim = review(root, study, raws[0])
    with pytest.raises(ValueError, match="successful attempt"):
        journal.check(root, [claim])
    git(root, "add", ".")
    git(root, "commit", "--quiet", "-m", "Keep both attempts")
    base = git(root, "rev-parse", "HEAD")
    journal.check_history(root, base)
    raws[0].unlink()
    with pytest.raises(ValueError, match="Preserve the finished attempt"):
        journal.check_history(root, base)


def test_editing_plan_after_running_invalidates_attempt(lab):
    root, study = lab
    assert journal.run(root, study) == 0
    plan = journal.load(study / "plan.json")
    plan["decision_rule"] = "Explain the outcome afterwards"
    journal.save(study / "plan.json", plan)
    with pytest.raises(ValueError, match="plan changed"):
        journal.check(root)


def test_retained_binary_survives_mutable_build_input(lab):
    root, study = lab
    store = root / "objects"
    plan = journal.read_plan(study)
    keep = journal.retain_inputs(root, plan, ["driver"], store)
    assert journal.retain_inputs(root, plan, ["driver"], store) == keep
    artifact = store / keep["driver"]
    original = (root / "driver.py").read_bytes()
    (root / "driver.py").write_bytes(b"rebuild")
    assert artifact.read_bytes() == original
    assert journal.sha(artifact) == keep["driver"]


def test_host_counters_wrap_and_unavailable_samples():
    import perf_host as host

    start = host.Reading(100, (2**32 - 2, 10, 6, 2), 2)
    finish = host.Reading(110, (1, 12, 11, 2), 17)
    assert host.interval(start, finish) == dict(
        wall_s=10, host_busy_fraction=0.5, child_cpu_s=15
    )
    assert host.interval(None, finish) is None
    assert host.interval(start, None) is None
    assert host.interval(start, start) is None
    assert host.interval(start, start._replace(at=101)) is None
    assert host.interval(start, finish._replace(children=0)) is None


def test_optional_host_sampling(monkeypatch):
    import perf_host as host

    monkeypatch.setattr(host.sys, "platform", "darwin")

    def missing_library(*args):
        raise OSError("no system counters")

    monkeypatch.setattr(host.ctypes, "CDLL", missing_library)
    assert host.sample() is None


@pytest.mark.parametrize("exit_code", [0, 7])
def test_only_command_interval_in_receipt(lab, monkeypatch, exit_code):
    import perf_host as host

    root, study = lab
    plan = journal.load(study / "plan.json")
    plan["command"][2] = str(exit_code)
    journal.save(study / "plan.json", plan)
    readings = iter(
        [
            host.Reading(10, (5, 4, 3, 2), 10),
            host.Reading(15, (6, 5, 5, 2), 12),
        ]
    )
    monkeypatch.setattr(host, "sample", lambda: next(readings))
    assert journal.run(root, study) == exit_code
    (receipt,) = study.glob("attempts/*/receipt.json")
    assert journal.load(receipt)["command_cpu"] == dict(
        wall_s=5, host_busy_fraction=0.5, child_cpu_s=2
    )
