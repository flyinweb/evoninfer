"""AX-03. Reproduce the frozen 1024/2048 Metal reader before distribution."""

import sys
from pathlib import Path
from unittest.mock import patch

import measure_mma_profile as profile
from check_agent_32k import require
from perf_journal import ROOT, load, sha

from evoninfer import config

FOLDER = profile.warm.FOLDERS["mma"]
REFERENCE = (
    ROOT
    / "docs/performance/experiments/mac16-stable-mma/attempts/20261219T182054Z-37c0412b"
)


def verify_reference():
    """Reject a substituted shader, binary, pack or test corpus before launch."""
    receipt = load(REFERENCE / "receipt.json")
    plan = load(REFERENCE.parents[1] / "plan.json")
    require(
        sha(REFERENCE / "cases.json") == receipt["case_sha256"]
        and sha(REFERENCE.parents[1] / "plan.json") == receipt["plan_sha256"]
        and (ROOT / plan["inputs"]["libggml-metal.so"]).parent == FOLDER,
        "Frozen reference changed",
    )
    for key, path in plan["inputs"].items():
        require(
            sha(ROOT / path) == receipt["inputs_sha256"][key], f"Changed {key}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        pm = profile.warm.study.pm
        with (
            patch.object(config, "paged_dir", lambda build: FOLDER),
            patch.dict(pm.LONG_BATCHES, {pm.COLD_MODE: profile.WIDTH}),
        ):
            raise SystemExit(profile.warm.study.serial.worker())
    verify_reference()
    with (
        patch.object(profile, "FOLDER", FOLDER),
        patch.object(profile, "__file__", __file__),
    ):
        profile.run(Path(sys.argv[1]))
