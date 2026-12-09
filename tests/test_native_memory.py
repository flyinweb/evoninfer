"""Exercise the shipping Metal buffer guard and owner-death monitor on macOS."""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        pytest.skip("Requires macOS and Apple Command Line Tools")
    binary = tmp_path_factory.mktemp("model-memory") / "budget-probe"
    pages = binary.with_suffix(".o")
    subprocess.run(
        [
            "xcrun",
            "clang++",
            "-std=c++17",
            "-fno-exceptions",
            "-fno-rtti",
            "-c",
            str(ROOT / "native/nanoattention/src/prefix_pages.cpp"),
            "-o",
            str(pages),
        ],
        check=True,
    )
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-fblocks",
            "-Wno-deprecated-declarations",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "IOKit",
            str(ROOT / "native/nanoattention/src/metal.m"),
            str(ROOT / "tests/native_memory_probe.m"),
            str(pages),
            "-lc++",
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def test_real_metal_budget_and_release(probe):
    env = dict(os.environ, EVONINFER_METAL_LIMIT_MIB="64")
    env.pop("EVONINFER_ENGINE_OWNER_PID", None)
    result = subprocess.run(
        [probe], env=env, capture_output=True, text=True, timeout=20
    )
    if result.returncode == 77:
        pytest.skip("Metal device unavailable")
    assert result.returncode == 0, result.stderr
    before, high, after = map(int, result.stdout.split())
    assert high > before and after < high


def test_orphaned_native_worker_exits_on_owner_death(probe):
    code = """
import os,subprocess,sys
child=subprocess.Popen([sys.argv[1],"watch"],env=dict(os.environ,EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),EVONINFER_METAL_LIMIT_MIB="64"),stdout=subprocess.PIPE,text=True)
ready=child.stdout.readline().strip()
print(child.pid if ready=="ready" else child.wait(),flush=True)
child.wait()
"""
    controller = subprocess.Popen(
        [sys.executable, "-c", code, str(probe)],
        stdout=subprocess.PIPE,
        text=True,
    )
    pid = None
    try:
        value = int(controller.stdout.readline())
        if value == 77:
            pytest.skip("Metal device unavailable")
        assert value > 100
        pid = value
        controller.kill()
        controller.wait(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = subprocess.run(
                ["ps", "-p", str(pid), "-o", "stat="],
                capture_output=True,
                text=True,
            )
            if state.returncode or "Z" in state.stdout:
                pid = None
                break
            time.sleep(0.04)
        assert pid is None
    finally:
        controller.kill()
        controller.wait(timeout=5)
        controller.stdout.close()
        if pid is not None:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
