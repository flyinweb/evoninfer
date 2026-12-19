"""AX-02. Replay the identical trace workload against the isolated placement candidate."""

import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac16_checkpoints as probe
import screen_mac16
from build_interior_reader import DEST
from check_agent_32k import require
from check_mac16_checkpoints import audit
from perf_journal import ROOT, load, sha

STUDY = ROOT / "docs/performance/experiments/mac16-interior-checkpoint"
CONTROL = probe.STUDY / "attempts/20261219T084822Z-6279d3f7"


def run(output):
    """Fail closed on an ineligible control or any additional reader change."""
    baseline = audit(CONTROL)
    require(
        baseline["placement_candidate"] and baseline["complete_grades"],
        "Missing baseline diagnosis",
    )
    control = load(CONTROL / "receipt.json")
    plan = load(STUDY / "plan.json")
    for key, digest in control["inputs_sha256"].items():
        if key not in ("libllama-server-impl.dylib", "base1", "base2"):
            require(
                sha(ROOT / plan["inputs"][key]) == digest,
                "Unexpected input change: " + key,
            )
    original = screen_mac16.server

    def launch(driver, *args, **kwargs):
        require(driver == probe.__file__, "Unrecognized driver")
        return original(__file__, *args, **kwargs)

    with patch.object(screen_mac16, "server", launch):
        probe.run(output)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        with patch.object(probe, "DEST", DEST):
            raise SystemExit(probe.worker())
    run(Path(sys.argv[1]))
