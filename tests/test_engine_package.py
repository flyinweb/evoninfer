"""Verify in-place upgrades of deterministic, same-size Python sources."""

import os
import runpy
import subprocess
import sys
from pathlib import Path


def test_reinstalled_launcher_ignores_old_timestamp_bytecode(tmp_path):
    package = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/package_engine.py")
    )
    launcher = tmp_path / "evoninfer"
    module = tmp_path / "probe.py"
    mock_uv = tmp_path / "uv"
    mock_uv.write_text(
        "#!/bin/sh\nexec \"$PROBE_PYTHON\" -c 'import probe; print(probe.VALUE)'\n"
    )
    mock_uv.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "PROBE_PYTHON": sys.executable,
    }
    for expected in ("first", "other"):
        module.write_text(f"VALUE = '{expected}'\n")
        os.utime(module, (0, 0))
        launcher.write_bytes(
            package["engine_launcher"]({"src/probe.py": module.read_bytes()})
        )
        launcher.chmod(0o755)
        result = subprocess.check_output(
            [launcher], cwd=tmp_path, env=env, text=True
        )
        assert result.strip() == expected
