"""Grade real Agent requests and locate rejected prefixes without retaining reply text."""

import argparse
import json
import os
import secrets
import tempfile
from pathlib import Path

from desktop_download import digest
from measure_m2_agent import CONTROL, run_seed
from perf_journal import save
from score_agent_trials import pool_trials

from evoninfer import config, hardware, model_files


def validate_counter(record):
    """Reject incomplete or contradictory per-proposal snapshots."""
    length = record["joint_hint_length"]
    matched = record["joint_matched_prefix"]
    accepted = record["joint_verified"]
    reads = record["joint_rollback_bytes"]
    if (
        not 3 <= length <= 48
        or not 0 <= matched <= length
        or accepted not in (0, length)
        or (accepted > 0) != (matched == length)
        or record["joint_target_seconds"] <= 0
        or record["joint_snapshot_seconds"] < 0
        or record["joint_restore_seconds"] < 0
        or (reads > 0) != (record["joint_snapshot_seconds"] > 0)
        or (
            (reads > 0 and not accepted)
            != (record["joint_restore_seconds"] > 0)
        )
    ):
        raise ValueError("Incomplete resident verification counters")


def main():
    """Observe two dev and two holdout workers using the original grading path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(CONTROL.read_bytes())
    build = Path(os.environ["EVON_RESIDENT_COUNTER_BUILD"]).resolve()
    ref = Path(os.environ["EVON_JOINT_BUILD"]).resolve()
    bundle = build / "bundle"
    measured = json.loads((bundle / "manifest.json").read_bytes())
    previous = json.loads((ref / "bundle/manifest.json").read_bytes())
    if (
        hardware.identity() != base["hardware"]
        or measured["source_sha256"] != previous["source_sha256"]
    ):
        raise ValueError("The reference Mac or resident shaders changed")
    for role in ("target", "draft"):
        for entry in model_files.catalog()[
            "MLX Q4" if role == "target" else "DFlash2"
        ]["files"]:
            model_files.verify_file(
                config.model_path(role) / entry["path"], entry, lambda: None
            )
    report = dict(
        hardware=base["hardware"],
        native_sha256=digest(build / "native/bin/nano"),
        bundle_files={
            p.name: digest(p) for p in bundle.iterdir() if p.is_file()
        },
        timing_mode="loaded-diagnostic",
        arms=[],
    )

    def checkpoint():
        save(args.output, report)

    checkpoint()
    for seed in (1208, 91219, 91219, 1208):
        with tempfile.TemporaryDirectory() as home:
            arm = dict(seed=seed, profile="resident-vector", outside_cpu={})
            report["arms"].append(arm)
            checkpoint()
            run_seed(
                "resident-vector",
                seed,
                Path(home),
                build,
                bundle,
                secrets.token_urlsafe(32),
                arm,
                checkpoint,
                timed_cpu=True,
                record_contended=True,
            )
            frozen = [t for t in base["trials"] if t["seed"] == seed]
            pool_trials([arm["trial"]], {"trials": frozen})
            if not arm["joint"]:
                raise ValueError(
                    "No real proposed turn reached the native verifier"
                )
            for row in arm["joint"]:
                validate_counter(row)
            checkpoint()


if __name__ == "__main__":
    main()
