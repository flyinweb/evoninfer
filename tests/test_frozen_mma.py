"""Failure injection for AX-03 without Metal, model weights or a signed app."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_dispatch_and_failure_latch(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    binary = tmp_path / "guard"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            ROOT / "native/evon-ple",
            "-x",
            "c++",
            "-",
            "-o",
            binary,
        ],
        input=r"""
#include "frozen_mma.h"
#include <cassert>
#include <initializer_list>
struct Pipeline { int pipeline; };
int main() {
    using evon::allows_matrix;
    const char *gpu = "Apple M2 Max", *profile = "iq1-expert-v1";
    for (auto rows : {1024, 2048}) {
        assert(allows_matrix(profile, gpu, true, rows, 2051, 2080));
        assert(!allows_matrix(nullptr, gpu, true, rows, 2051, 2080));
        assert(!allows_matrix("other", gpu, true, rows, 2051, 2080));
        assert(!allows_matrix(profile, "Apple M1", true, rows, 2051, 2080));
        assert(!allows_matrix(profile, gpu, false, rows, 2051, 2080));
        assert(!allows_matrix(profile, gpu, true, rows, 2052, 2080));
        assert(!allows_matrix(profile, gpu, true, rows, 2051, 2048));
        assert(!allows_matrix(profile, gpu, true, rows, 0, 0));
    }
    for (auto rows : {1, 512, 1023, 1025, 2047, 2049, 4096})
        assert(!allows_matrix(profile, gpu, true, rows, 2051, 2080));
    for (int failure : {0, 1}) {
        std::atomic<bool> disabled{false};
        bool matrix = true;
        int compiled = 0, stock = 0;
        auto run = [&](bool allowed, int id) {
            return evon::select_pipeline(allowed, matrix, disabled,
                [&] { ++compiled; return Pipeline{id}; },
                [](Pipeline p) { assert(p.pipeline != 0); return p.pipeline == 2; },
                [&] { ++stock; return Pipeline{3}; }).pipeline;
        };
        assert(run(false, 2) == 3 && !matrix && compiled == 0 && !disabled);
        assert(run(true, 2) == 2 && matrix && !disabled);
        assert(run(true, failure) == 3 && !matrix && disabled);
        assert(run(true, 2) == 3 && !matrix && compiled == 2 && stock == 3);
    }
}
""",
        text=True,
        check=True,
    )
    subprocess.run([binary], check=True)


def test_staging_preserves_reader(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import build_frozen_mma as build

    source, dest = tmp_path / "stock", tmp_path / "candidate"
    source.mkdir()
    module = source / "libggml-metal.so"
    module.write_bytes(b"stock")
    monkeypatch.setattr(build, "guarded_overlay", lambda _: "patch")

    def compile_module(work, temp, **kwargs):
        raise OSError("compile failed")

    monkeypatch.setattr(build, "build_reader", compile_module)
    with pytest.raises(OSError, match="compile failed"):
        build.stage_reader(tmp_path, source, dest)
    assert not dest.exists() and module.read_bytes() == b"stock"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        build.stage_reader(tmp_path, source, dest)


def test_no_research_io_or_assertion():
    code = (ROOT / "native/evon-ple/frozen-mma.patch").read_text()
    added = "\n".join(
        line for line in code.splitlines() if line.startswith("+")
    )
    assert all(x not in added for x in ("AX03_SHAPE", "fopen(", "GGML_ASSERT"))


def test_release_decision_rejects_pooling_and_duplicate_processes(
    tmp_path, monkeypatch
):
    import json

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import qualify_frozen_mma as gate

    def staged(name, index):
        folder = tmp_path / name / "attempts" / str(index)
        folder.mkdir(parents=True)
        (folder.parent.parent / "plan.json").write_text(
            json.dumps(
                {
                    "workload": f"mac16-{name}-mma-v{2 if name == 'guarded' else 1}"
                }
            )
        )
        (folder / "cases.json").write_text(
            json.dumps({"startup": {"active": {}, "id": str(index)}})
        )
        (folder / "receipt.json").write_text(
            json.dumps(
                {"inputs_sha256": {}, "hardware": {}, "case_sha256": str(index)}
            )
        )
        return folder

    first, second, third = (
        staged("frozen", 1),
        staged("guarded", 2),
        staged("guarded", 3),
    )
    good = dict(
        matching_frozen=True, repeat_pass=True, warm_pass=True, cold_pass=False
    )
    original = dict(
        good,
        score=dict(attempted=200, correct=186),
        cohort_pass=True,
        raw_negative=dict(unwanted=[], truncated=[]),
    )
    monkeypatch.setattr(gate, "frozen", lambda _: original)
    monkeypatch.setattr(gate, "guarded", lambda _: good)
    assert not gate.assess([first, second])["gates"]["engineered_repeats"]
    with pytest.raises(ValueError, match="Duplicate"):
        gate.assess([first, second, second])
    checks = gate.assess([first, second, third])
    assert all(checks["gates"].values())
    assert not checks["challenge_under_40s"] and not checks["product_qualified"]
    original["raw_negative"]["unwanted"].append("forbidden")
    original["score"]["correct"] = 185
    monkeypatch.setattr(
        gate, "guarded", lambda p: dict(good, repeat_pass=p == second)
    )
    flags = gate.assess([first, second, third])["gates"]
    assert (
        not flags["engineered_repeats"]
        and not flags["safe_abstentions"]
        and not flags["typed_first_calls"]
    )


def test_trace_distinguishes_unavailable_bytes_from_different_fields(
    monkeypatch,
):
    import copy

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import qualify_frozen_mma as gate

    reference = gate.load(gate.REFERENCE / "cases.json")
    current = copy.deepcopy(reference)
    cold = current["cold"][0]["calls"][0]
    cold.update(text="", parts=[])
    report = gate.trace_comparison(reference, current)
    assert len(report["stream_unavailable"]) == 6
    assert not report["field_mismatches"] and not report["stream_mismatches"]
    cold["arguments"]["ticket"] = False
    reference["cold"][0]["calls"][0]["arguments"]["ticket"] = 0
    current["warm"][0]["calls"][1]["text"] += " "
    report = gate.trace_comparison(reference, current)
    assert report["field_mismatches"] == ["cold/agent/action"]
    assert report["stream_mismatches"] == ["warm/agent/receipt"]
    current["warm"].pop()
    with pytest.raises(ValueError):
        gate.trace_comparison(reference, current)


def test_every_catalog_device_routes_unqualified_shapes_to_stock(tmp_path):
    """Simulated device strings validate dispatch only, never physical compatibility."""
    import json

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    catalog = json.loads(
        (ROOT / "src/evoninfer/data/mac-hardware.json").read_text()
    )
    binary = tmp_path / "routing"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            ROOT / "native/evon-ple",
            "-x",
            "c++",
            "-",
            "-o",
            binary,
        ],
        input=r"""
#include "frozen_mma.h"
#include <iostream>
struct Pipeline { int pipeline; };
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        for (int rows : {512, 1024, 2048, 4096}) {
            const bool allowed = evon::allows_matrix("iq1-expert-v1", argv[i],
                                                      true, rows, 2051, 2080);
            std::atomic<bool> disabled{false};
            bool matrix = false;
            int lookups = 0;
            auto p = evon::select_pipeline(allowed, matrix, disabled,
                [&] { ++lookups; return Pipeline{1}; },
                [](Pipeline) { return true; }, [] { return Pipeline{2}; });
            std::cout << p.pipeline << matrix << lookups << disabled << '\n';
        }
    }
}
""",
        text=True,
        check=True,
    )
    devices = ["Apple " + item["name"] for item in catalog["devices"]]
    assert devices.count("Apple M2 Max") == 1
    devices += ["Apple M2 Max Pro", "Apple M2 Max ", "Unknown", ""]
    routes = subprocess.check_output([binary, *devices], text=True).splitlines()
    assert routes == [
        "1110" if gpu == "Apple M2 Max" and rows in (1024, 2048) else "2000"
        for gpu in devices
        for rows in (512, 1024, 2048, 4096)
    ]
