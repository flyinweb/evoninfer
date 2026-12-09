"""Exercise the desktop release from a clean home without network access."""

import argparse
import subprocess
import tempfile
from pathlib import Path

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
                resources / "harness/deepseek-harness-sdk-runtime-macos-arm64",
                "--version",
            ]
        )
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
