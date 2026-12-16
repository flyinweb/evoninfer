"""Exercise the desktop release from a clean home without network access."""

import argparse
import http.client
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from bundle_work_plugins import LIGHTPANDA_VERSION, signed_helper

IMPORT_CHECK = """
import sys
from pathlib import Path

from PIL import Image
from jinja2 import Template
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer
import evoninfer, numpy
root = Path(sys.argv[1]).resolve()
assert Path(sys.prefix).resolve() == root / 'python'
assert Path(evoninfer.__file__).resolve().is_relative_to(root / 'src')
assert all(Path(p).resolve().is_relative_to(root) for p in sys.path)
assert Tokenizer(models.WordLevel({'ok': 0})).encode('ok').ids == [0]
assert Template('{{ n }}').render(n=42) == '42'
assert int(numpy.array([20, 22]).sum()) == 42
assert Image.new('RGB', (1, 1)).size == (1, 1)
"""
GRADE_CHECK = """
from evoninfer.code_eval import grade
result = grade('transpose', "def transpose(text): return text")
assert result['ran'] == result['total'] == 12 and result['failed'] > 0, result
"""


def check_bot_workspace(resources, env):
    """Boot the real web profile with Internet access denied and verify its local login."""
    home = Path(env["HOME"])
    (home / "Documents/deepseek-harness/default-workspace").mkdir(parents=True)
    log = home / "workspace-boot.log"
    policy = (
        "(version 1)(allow default)(deny network*)"
        '(allow network-bind (local ip "localhost:*"))'
        '(allow network-inbound (local ip "localhost:*"))'
        '(allow network-outbound (remote ip "localhost:*"))'
    )
    command = [
        "/usr/bin/sandbox-exec",
        "-p",
        policy,
        resources / "harness/evonbot",
        "--profile",
        "web",
        "--no-open",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
    ]
    with log.open("wb") as output:
        proc = subprocess.Popen(
            command,
            env={**env, "DSH_HOME": str(home / "harness")},
            cwd=home,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and proc.poll() is None:
                match = re.search(
                    rb"http://127\.0\.0\.1:(\d+)(/\?token=[A-Za-z0-9_%.-]+)",
                    log.read_bytes(),
                )
                if match:
                    conn = http.client.HTTPConnection(
                        "127.0.0.1", int(match[1]), timeout=5
                    )
                    try:
                        conn.request("GET", match[2].decode("ascii"))
                        response = conn.getresponse()
                        if response.status in (
                            200,
                            302,
                            303,
                            307,
                        ) and response.getheader("Set-Cookie"):
                            return
                        raise RuntimeError(
                            "EvonBot did not issue a local session cookie"
                        )
                    finally:
                        conn.close()
                time.sleep(0.15)
            raise RuntimeError(
                "The packaged EvonBot workspace failed to open offline"
            )
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def check(resources):
    """Run the installed binaries using system utilities and a new home."""
    resources = resources.resolve()
    engine = resources / "local-engine"
    python = engine / "python/bin/python3.12"
    offline = [
        "/usr/bin/sandbox-exec",
        "-p",
        "(version 1)(allow default)(deny network*)",
    ]
    with tempfile.TemporaryDirectory() as home:
        env = dict(
            HOME=home,
            PATH="/usr/bin:/bin",
            TMPDIR=home,
            LC_ALL="C",
            HF_HUB_OFFLINE="1",
            UV_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )

        def run(command):
            subprocess.run(command, cwd=home, env=env, check=True, timeout=100)

        run([*offline, resources / "evoninfer-client-host", "selftest"])
        run(
            [
                *offline,
                resources / "harness/evonbot",
                "--version",
            ]
        )
        modules = resources / "harness/node/node_modules"
        helper = signed_helper(modules)
        artwork = (
            Path(__file__).resolve().parents[1]
            / "desktop/src-tauri/icons/icon.icns"
        )
        for root in (resources, helper / "Contents/Resources"):
            if (root / "icon.icns").read_bytes() != artwork.read_bytes():
                raise RuntimeError(
                    f"Packaged Mac icon differs from source in {root}"
                )
        plugin = modules / "@evoninfer/work-browser/index.js"
        actual = subprocess.check_output(
            [*offline, plugin.parent / "bin/lightpanda", "version"],
            env={**env, "LIGHTPANDA_DISABLE_TELEMETRY": "true"},
            cwd=home,
            text=True,
            timeout=20,
        ).strip()
        if actual != LIGHTPANDA_VERSION:
            raise RuntimeError("Unexpected packaged Lightpanda version")
        code = (
            "const {apply} = await import(" + json.dumps(plugin.as_uri()) + ");"
            "const names = []; apply({ on() {}, effect() {}, agentPresets: { composedPreset: id => id }, "
            "tools: { register(t, scope) { if (scope && !scope.when({agent: {ctx: 'evon-essentials'}})) "
            "throw Error('Browser unavailable in ordinary Work'); names.push(t.name); } } });"
            "if (!names.includes('browser_open') || names.length !== 7) process.exit(1);"
        )
        run(
            [
                *offline,
                resources / "harness/bin/node",
                "--input-type=module",
                "-e",
                code,
            ]
        )
        check_bot_workspace(resources, env)
        reader = engine / "libexec/llama/llama-server"
        if reader.exists():
            run([*offline, reader, "--version"])
        run([*offline, engine / "evoninfer", "selftest"])
        run([*offline, python, "-I", "-B", "-c", IMPORT_CHECK, engine])
        # The opt-in grader starts its own more restrictive seatbelt profile.
        run([python, "-I", "-B", "-c", GRADE_CHECK])
        if (Path(home) / ".local/share/uv").exists():
            raise RuntimeError(
                "The packaged runtime attempted to provision Python"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    check(parser.parse_args().resources)
