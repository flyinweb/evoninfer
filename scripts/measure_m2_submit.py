"""Measure earlier Metal submissions on two real four-client Agent seed pairs."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import measure_m2_agent as agent
import measure_m2_service_prefix as prefix
import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from measure_m2_shard_layout import verify_models
from perf_journal import save

from evoninfer import config, hardware

CONTROL = "service-prefix"
CANDIDATE = "service-early-submit"
SCHEDULE = (
    (1217, CONTROL),
    (1217, CANDIDATE),
    (28301, CANDIDATE),
    (28301, CONTROL),
)


def submissions(arm):
    """Count only extra wide-forward submissions observed inside a graded request."""
    totals = {}
    frames = [f for f in arm["frames"] if f["request_id"]]
    for phase in ("prefill", "decode"):
        values = [f[phase + "_extended_submits"] for f in frames]
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError("Invalid native submission counter")
        totals[phase] = sum(values)
    if not frames or any(f["wide_cold_calls"] for f in frames):
        raise ValueError("Missing frames or an unexpected wide projection")
    if (totals["prefill"] > 0) != (arm["profile"] == CANDIDATE) or (
        arm["profile"] == CONTROL and totals["decode"]
    ):
        raise ValueError("Recorded submissions do not match the serving policy")
    return totals


def trajectories(arm):
    """Keep each turn's ordered native output digests, including retried frames."""
    frames = {}
    for row in arm["frames"]:
        if row["request_id"] and row["output_tokens"]:
            frames.setdefault(row["request_id"], []).append(
                row["output_sha256"]
            )
    return {
        (case["index"], turn): frames[request["id"]]
        for case in arm["trial"]["cases"]
        for turn, request in enumerate(case["requests"], 1)
    }


def compare_pair(control, candidate):
    """Compare graded rates, tail latency and both native output sequences per ticket."""
    before, after = control["trial"], candidate["trial"]
    left, right = trajectories(control), trajectories(candidate)
    if left.keys() != right.keys() or len(left) != 16:
        raise ValueError("Incomplete four-client trajectories")
    changed = [list(key) for key in sorted(left) if left[key] != right[key]]
    gain = after["correct_per_minute"] / before["correct_per_minute"] - 1
    valid = all(
        arm["warmup_passed"]
        and arm["trial"]["passed"] == 8
        and not arm["outside_cpu"]["contended"]
        and all(f["pressure"] == 1 for f in arm["frames"])
        for arm in (control, candidate)
    )
    return dict(
        seed=control["seed"],
        correct_gain=gain,
        control_p95_s=before["p95_job_s"],
        candidate_p95_s=after["p95_job_s"],
        changed_output_turns=changed,
        advance=bool(
            valid and gain >= 0.05 and after["p95_job_s"] <= before["p95_job_s"]
        ),
    )


def main():
    """Run the preregistered service order on the authenticated reference hardware."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reference, receipt = reviewed(args.source)
    frozen = json.loads(agent.CONTROL.read_bytes())
    original = Path(os.environ["EVON_SUBMIT_REFERENCE"]).resolve()
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    archive = {
        p.name: digest(p) for p in (build / "bundle").iterdir() if p.is_file()
    }
    host = hardware.identity()
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    worker = digest(build / "native/bin/nano")
    if (
        host != reference["hardware"]
        or host != frozen["hardware"]
        or archive != reference["bundle_files"]
        or fusion != receipt["inputs_sha256"]["fusion"]
        or digest(original / "native/bin/nano") != reference["worker_sha256"]
        or worker == reference["worker_sha256"]
    ):
        raise ValueError(
            "Reference hardware, worker, fusion or strict archive is inconsistent"
        )
    report = dict(
        hardware=host,
        worker_sha256=worker,
        reference_worker_sha256=reference["worker_sha256"],
        source_sha256=gate.source_digest(),
        reference_sha256=digest(args.source),
        fusion_sha256=fusion,
        bundle_files=archive,
        arms=[],
        pairs=[],
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    verify_models(config.model_path("target"), config.model_path("draft"))
    agent.server = prefix.server
    for seed, profile in SCHEDULE:
        arm = dict(
            seed=seed, profile=profile, outside_cpu={}, warmup_passed=None
        )
        report["arms"].append(arm)
        checkpoint()
        prefix.run_traced_arm(arm, build, frozen, checkpoint)
        arm["extended_submits"] = submissions(arm)
        checkpoint()
    for seed in (1217, 28301):
        by_profile = {
            a["profile"]: a for a in report["arms"] if a["seed"] == seed
        }
        report["pairs"].append(
            compare_pair(by_profile[CONTROL], by_profile[CANDIDATE])
        )
    report["advance"] = all(pair["advance"] for pair in report["pairs"])
    checkpoint()


if __name__ == "__main__":
    main()
