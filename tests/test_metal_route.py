"""AX-03/09. Device selection is local, fail-closed and independent of the model tier."""

import dataclasses
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evoninfer import mac_profiles, memory
from evoninfer import paged_model as pm
from evoninfer.engine import gguf
from evoninfer.engine import metal_route as route

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/mac-adaptive-mma"
ATTEMPT = STUDY / "attempts/20261220T050912Z-018a71fe"
GIB = 1 << 30


@pytest.fixture
def sample():
    return json.loads((ATTEMPT / "cases.json").read_text())


@pytest.fixture
def reader():
    return pm.Reader(
        pm.VARIANT,
        True,
        64,
        2048,
        physical_bytes=16 * GIB,
        prefill=pm.COLD_MODE,
    )


def test_archived_votes(sample, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import qualify_adaptive_mma

    result = qualify_adaptive_mma.audit(ATTEMPT)
    assert result == json.loads((STUDY / "audit.json").read_text())
    assert result["stable"] and not result["product_qualified"]
    assert len(sample["attempts"]) == 3


def test_memory_matrix_does_not_silently_downgrade_for_mma(reader):
    for device in mac_profiles.catalog()["devices"]:
        for gib in device["memory"]:
            host = dict(
                chip="Apple " + device["name"],
                ram_bytes=gib * GIB,
                os="macOS 15",
                arch="arm64",
                gpu_cores=8,
            )
            budget = host["ram_bytes"] * 3 // 4
            profile = mac_profiles.recommend(
                host, budget, native=True, paged=True, sparse=True
            )
            expected = (
                "q4-draft"
                if gib >= 64
                else "q4"
                if gib >= 48
                else "iq2"
                if gib >= 32
                else "iq1"
            )
            assert profile["id"] == expected
            if expected == "iq1":
                assert route.eligible(host, budget, reader)
            elif expected == "iq2":
                assert not route.eligible(
                    host,
                    budget,
                    dataclasses.replace(
                        reader, variant=pm.BALANCED, prefill=pm.IQ2_COLD_MODE
                    ),
                )
    assert not route.eligible(
        dict(host, ram_bytes=16 * GIB), 12 * GIB + 1, reader
    )
    assert not route.eligible(host, 12 * GIB - 1, reader)
    assert not route.eligible(dict(host, gpu_cores=None), 12 * GIB, reader)
    assert not route.eligible(dict(host, arch="x86_64"), 12 * GIB, reader)


@pytest.mark.parametrize(
    "change",
    [
        dict(metal=False),
        dict(draft="draft"),
        dict(row_mib=0),
        dict(microbatch=256),
        dict(prefill=pm.BRANCH_MODE),
        dict(variant=pm.BALANCED),
    ],
)
def test_manual_and_incompatible_profiles_are_untouched(change, sample, reader):
    assert not route.eligible(
        sample["host"], 12 * GIB, dataclasses.replace(reader, **change)
    )


@pytest.mark.parametrize(
    "key,bad",
    [
        ("simd", 16),
        ("gpu", "Apple M1"),
        ("apple7", False),
        ("unified", False),
        ("threads", 64),
        ("working_set", 0),
        ("ram", 0),
    ],
)
def test_actual_metal_capabilities_override_catalog(sample, key, bad):
    lines = sample["attempts"][0]["lines"]
    caps = json.loads(lines[0])
    caps[key] = bad
    lines[0] = json.dumps(caps)
    with pytest.raises(ValueError):
        route.grade(lines, sample["host"])


@pytest.mark.parametrize(
    "index,column,bad",
    [
        (1, 4, "nan"),
        (6, 5, "0.001"),
        (6, 8, "false"),
        (7, 0, "256"),
        (10, 3, "inf"),
        (11, 6, "-1"),
        (25, 7, "false"),
    ],
)
def test_reject_broken_or_incomplete_output(sample, index, column, bad):
    lines = sample["attempts"][0]["lines"]
    parts = lines[index].split()
    parts[column] = bad
    lines[index] = " ".join(parts)
    with pytest.raises(ValueError):
        route.grade(lines, sample["host"])
    with pytest.raises(ValueError):
        route.grade(lines[:-1], sample["host"])


def test_each_width_can_fall_back_without_changing_its_sibling(sample):
    lines = sample["attempts"][0]["lines"]
    fields = lines[10].split()
    fields[3] = "100"
    lines[10] = " ".join(fields)
    verdict = route.grade(lines, sample["host"])["widths"]
    assert not verdict["2048"]["enabled"] and verdict["1024"]["enabled"]


def test_no_pressure_probe_and_bounded_failure(
    tmp_path, sample, reader, monkeypatch
):
    mock = Mock(side_effect=subprocess.TimeoutExpired("check", 45))
    monkeypatch.setattr(subprocess, "run", mock)
    monkeypatch.setattr(route, "_verify", lambda _: "module")
    monkeypatch.setattr(memory, "pressure", lambda: 2)
    args = (tmp_path, sample["host"], 12 * GIB, reader)
    assert not route.calibrate(*args)["rows"]
    mock.assert_not_called()
    monkeypatch.setattr(memory, "pressure", lambda: 1)
    assert not route.calibrate(*args)["rows"]
    assert mock.call_args.kwargs["timeout"] == 45
    assert set(mock.call_args.kwargs["env"]) == {"PATH"}


def test_tampered_helper_is_not_executed(tmp_path, sample, reader, monkeypatch):
    monkeypatch.setattr(memory, "pressure", lambda: 1)
    (tmp_path / route.MARKER).write_text(
        json.dumps(
            dict(
                shader=route.SHADER,
                assets=dict.fromkeys(route.ASSETS, "0" * 64),
            )
        )
    )
    (tmp_path / route.ASSETS[0]).write_text("replaced")
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    assert not route.calibrate(tmp_path, sample["host"], 12 * GIB, reader)[
        "rows"
    ]
    run.assert_not_called()


def test_worker_only_selection_and_cache_isolation(
    tmp_path, sample, reader, monkeypatch
):
    backend = SimpleNamespace(
        reader=reader,
        binary=tmp_path / "llama-server",
        profile={},
        store=SimpleNamespace(profile=[]),
    )
    assert route.configure(backend, sample["host"], 12 * GIB).reader is reader
    (tmp_path / route.MARKER).touch()
    monkeypatch.setattr(
        route, "calibrate", lambda *args, **kw: dict(rows=[1024], reason="test")
    )
    monkeypatch.setattr(memory, "pressure", lambda: 1)
    monkeypatch.setenv("EVON_MMA_ROWS", "inherited")
    route.configure(backend, sample["host"], 12 * GIB)
    args = gguf.worker_command(backend.binary, "weights", "socket", 32768)
    command = backend.reader.configure(args)
    assert command[:3] == [
        "/usr/bin/env",
        "EVON_MMA_GPU=Apple M2 Max",
        "EVON_MMA_ROWS=1024",
    ]
    assert command[3:] == reader.configure(args)
    assert os.environ["EVON_MMA_ROWS"] == "inherited"
    assert backend.store.profile[-1] == [1024]
    monkeypatch.setattr(memory, "pressure", lambda: 2)
    assert backend.reader.configure(args)[2] == "EVON_MMA_ROWS="
    assert backend.store.profile[-1] == []
    assert backend.profile["metal_launch_rows"] == []
    assert backend.profile["metal_calibration"]["rows"] == [1024]


def test_cpp_calibration_is_device_bound(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    exe = tmp_path / "adaptive"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Werror",
            "-I",
            ROOT / "native/evon-ple",
            "-x",
            "c++",
            "-",
            "-o",
            exe,
        ],
        input=r"""
#include "adaptive_mma.h"
#include <cassert>
#include <initializer_list>
int main(int argc, char** argv) {
    for (int i=1; i<argc; ++i) {
        const auto name=argv[i];
        using evon::calibrated_matrix;
        for (int n : {1024,2048}) {
            assert(calibrated_matrix("1024,2048",name,name,true,true,true,n,2051,2080));
            assert(calibrated_matrix("1024",name,name,true,true,true,n,1,32)==(n==1024));
            assert(calibrated_matrix("2048",name,name,true,true,true,n,32,32)==(n==2048));
            assert(!calibrated_matrix("1024,2048","different",name,true,true,true,n,32,32));
            assert(!calibrated_matrix("1024,2048",name,name,false,true,true,n,32,32));
            assert(!calibrated_matrix("1024,2048",name,name,true,false,true,n,32,32));
            assert(!calibrated_matrix("1024,2048",name,name,true,true,false,n,32,32));
            assert(!calibrated_matrix("1024,2048",name,name,true,true,true,n,2052,2080));
            assert(!calibrated_matrix("1024,2048",name,name,true,true,true,n,33,32));
            assert(!calibrated_matrix(nullptr,name,name,true,true,true,n,32,32));
            assert(!calibrated_matrix("1024,2048x",name,name,true,true,true,n,32,32));
        }
        assert(!calibrated_matrix("1024,2048",name,name,true,true,true,512,32,32));
    }
}
""",
        text=True,
        check=True,
    )
    subprocess.run(
        [
            exe,
            *["Apple " + d["name"] for d in mac_profiles.catalog()["devices"]],
        ],
        check=True,
    )


def test_observer_accepts_the_explicit_empty_record(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import measure_adaptive_mma as service

    folder = tmp_path / "candidate"
    folder.mkdir()
    (folder / route.MARKER).touch()
    backend = SimpleNamespace(
        reader=None, binary=folder / "llama-server", profile={}
    )
    monkeypatch.setattr(service, "DESTINATION", folder)
    monkeypatch.setattr(
        service.guarded, "worker", lambda: route.configure(backend, {}, 0)
    )
    monkeypatch.setattr(route.providers, "PAGED", route.ORIGINAL)
    monkeypatch.setattr(
        route.providers, "REGISTRY", dict(route.providers.REGISTRY)
    )
    capture = tmp_path / "record.json"
    monkeypatch.setenv("AX09_CAPTURE", str(capture))
    assert service.worker() is backend
    assert json.loads(capture.read_text())["choice"]["rows"] == []


def test_provider_registration_uses_staged_build_only(tmp_path, monkeypatch):
    from evoninfer import config, launcher
    from evoninfer.engine import providers

    monkeypatch.setattr(config, "paged_dir", lambda _: tmp_path)
    monkeypatch.setattr(providers, "REGISTRY", dict(providers.REGISTRY))
    monkeypatch.setattr(providers, "PAGED", route.ORIGINAL)
    monkeypatch.setenv("EVON_MMA_GPU", "unverified")
    monkeypatch.setenv("EVON_MMA_ROWS", "1024,2048")
    from evoninfer import cli

    monkeypatch.setattr(cli, "main", lambda: providers.PAGED)
    assert launcher.main() is route.ORIGINAL
    assert "EVON_MMA_ROWS" not in os.environ
    assert "EVON_MMA_GPU" not in os.environ
    (tmp_path / route.MARKER).touch()
    staged = launcher.main()
    assert staged.build is route._build
    assert providers.REGISTRY[staged.name] is staged
    assert launcher.main().build is route._build


def test_registration_closes_guard_and_backend_on_failure(monkeypatch):
    backend = Mock()
    monkeypatch.setattr(
        route, "ORIGINAL", Mock(build=Mock(return_value=backend))
    )
    monkeypatch.setattr(
        route, "configure", Mock(side_effect=RuntimeError("offline"))
    )
    with pytest.raises(RuntimeError, match="offline"):
        route._build(None, {}, {}, 12 * GIB)
    backend.guard.close.assert_called_once_with()
    backend.close.assert_called_once_with()


def test_future_device_must_pass_the_same_probe(sample):
    host = dict(sample["host"], chip="Apple M99")
    lines = sample["attempts"][0]["lines"]
    with pytest.raises(ValueError):
        route.grade(lines, host)
    lines[0] = json.dumps(dict(json.loads(lines[0]), gpu=host["chip"]))
    assert all(
        v["enabled"] for v in route.grade(lines, host)["widths"].values()
    )


def test_coverage_never_counts_simulated_memory_as_physical(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import metal_coverage

    cells = metal_coverage.coverage()["catalog"]
    assert len(cells) == len(list(mac_profiles.profiles()))
    (reference,) = [
        r for r in cells if r["chip"] == "M2 Max" and r["ram_gib"] == 96
    ]
    assert any(p["attempt"] == ATTEMPT.name for p in reference["probes"])
    for row in cells:
        for item in row["probes"] + row["service_attempts"]:
            assert item["ram_bytes"] == row["ram_gib"] << 30
            assert item["chip"] == "Apple " + row["chip"]
            if item["status"] != "complete":
                assert not {"votes", "repeat_pass", "cold_pass"} & item.keys()


def test_service_replay_and_admission_are_independent(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import measure_adaptive_mma as service

    folder = STUDY.with_name("mac16-adaptive-stability")
    result = service.audit(folder / "attempts/20261220T051711Z-1ce03d72")
    assert result == json.loads((folder / "audit.json").read_text())
    assert result["matched_stream"] and result["repeat_pass"]
    assert result["warm_pass"] and not result["cold_pass"]
    assert not result["product_qualified"]
    rejected = STUDY.with_name("mac16-adaptive-replay")
    with pytest.raises(ValueError, match="busy admission"):
        service.audit(rejected / "attempts/20261220T051239Z-3c5506e5")


def test_removed_helper_is_rejected_before_open(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_adaptive_fallback as fallback

    digests = {}
    for name in route.ASSETS:
        asset = tmp_path / name
        asset.write_bytes(name.encode())
        digests[name] = fallback.sha(asset)
    (tmp_path / route.MARKER).write_text(
        json.dumps(dict(shader=route.SHADER, assets=digests))
    )
    assert route._verify(tmp_path) == digests["libggml-metal.so"]
    with pytest.raises(ValueError, match="isolated fault"):
        fallback.inspect_copy(tmp_path)
    (tmp_path / "evon-metal-check").unlink()
    assert fallback.inspect_copy(tmp_path)["evon-metal-check"] is None
    with pytest.raises(ValueError, match="Invalid Metal calibration evidence"):
        route._verify(tmp_path)
    (tmp_path / "llama-server").write_bytes(b"changed")
    with pytest.raises(ValueError, match="isolated fault"):
        fallback.inspect_copy(tmp_path)


def test_missing_helper_v1_rejection_is_retained(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_adaptive_fallback as fallback

    previous = STUDY.with_name("mac16-adaptive-fallback")
    with pytest.raises(ValueError, match="Wrong worker, binary or fallback"):
        fallback.audit(previous / "attempts/20261220T052527Z-c23956ed")


@pytest.mark.parametrize(
    "chip,ratios,expected",
    [
        ("Apple M1", (0.95, 0.99), []),
        ("Apple M2 Pro", (0.50, 0.95), [2048]),
        ("Apple M3", (0.90, 0.40), [1024]),
        ("Apple M4 Max", (0.45, 0.60), [1024, 2048]),
        ("Apple M5", (0.71, 0.70), [1024]),
    ],
)
def test_synthetic_speed_votes_do_not_depend_on_model_name(
    sample, chip, ratios, expected
):
    # Deliberately invented timings check the policy, never silicon performance.
    lines = sample["attempts"][0]["lines"]
    for name in (chip, "Apple M2 Max"):
        host = dict(sample["host"], chip=name)
        lines[0] = json.dumps(dict(json.loads(lines[0]), gpu=name))
        for i, line in enumerate(lines[7:], 7):
            fields = line.split()
            ratio = ratios[0 if fields[0] == "2048" else 1]
            fields[3] = str(100 * ratio if fields[2] == "8" else 100)
            lines[i] = " ".join(fields)
        votes = route.grade(lines, host)["widths"]
        assert (
            sorted(int(n) for n, v in votes.items() if v["enabled"]) == expected
        )


def test_pressure_during_probe_revokes_both_votes(
    tmp_path, sample, reader, monkeypatch
):
    output = "\n".join(sample["attempts"][0]["lines"]).encode()
    monkeypatch.setattr(route, "_verify", lambda _: "module")
    monkeypatch.setattr(
        subprocess, "run", Mock(return_value=SimpleNamespace(stdout=output))
    )
    monkeypatch.setattr(memory, "pressure", Mock(side_effect=[1, 2]))
    decision = route.calibrate(tmp_path, sample["host"], 12 * GIB, reader)
    assert decision == dict(rows=[], reason="Memory pressure after calibration")


def test_private_fallback_responses_and_file_inventory(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_adaptive_fallback as fallback

    folder = STUDY.with_name("mac16-adaptive-recovery")
    attempt = folder / "attempts/20261220T052833Z-363bac5a"
    result = fallback.audit(attempt)
    assert result == json.loads((folder / "audit.json").read_text())
    assert result["passed"] == dict(schema=8, limit=8, recover=16)
    assert result["peak_bytes"] <= 12 * GIB
    assert not result["product_qualified"]
    original = fallback.load

    def changed(path):
        data = original(path)
        if path == attempt / "cases.json":
            data["assets_after"]["evon-metal-check"] = "0" * 64
        return data

    monkeypatch.setattr(fallback, "load", changed)
    with pytest.raises(ValueError, match="Reader contents"):
        fallback.audit(attempt)


def test_pre_transition_plans_are_replay_only(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import perf_journal as journal

    for name in ("mac-adaptive-mma", "mac16-adaptive-exit"):
        study = STUDY.with_name(name)
        plan = journal.read_plan(study)
        assert plan["inputs"]["route"].endswith(
            "/adaptive-v1/metal_route.py.txt"
        )
        assert journal.audited_source(
            plan, "route", route.__file__
        ) != journal.sha(Path(route.__file__))
        with pytest.raises(ValueError, match="Register a new plan"):
            journal.read_plan(study, execution=True)
        with pytest.raises(ValueError, match="Unexpected Metal audit"):
            journal.audited_source(plan, "route", __file__)
