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
