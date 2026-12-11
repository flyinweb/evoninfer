"""Measure speculative verification arrivals on the four-client reference-Mac workload."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import measure_m2_agent as agent
import measure_m2_http_queues as http
import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from experiments import verify_readiness
from experiments.host_load import wait_idle
from measure_m2_shard_layout import verify_models
from perf_journal import save

from evoninfer import config, hardware, memory

TRACE = "owner-verifier-trace"
STUDY = http.STUDY.with_name("m2max-http-verifier-readiness")


def server(command, env, log):
    """Use the identical owner-warm adapter on both private arms."""
    command = list(command)
    trace = command[3] == TRACE
    if trace:
        command[3] = http.OWNER_WARM
    return http.server(
        command, dict(env, EVON_VERIFY_READINESS="1" if trace else "0"), log
    )


def compare(serial, owner, traced, frozen):
    """Check the trace against fresh controls and the frozen seed's target."""
    observed = verify_readiness.summarize(traced["frames"])
    before, after = http.trajectories(owner), http.trajectories(traced)
    if len(before) != 16 or before.keys() != after.keys():
        raise ValueError("Could not match both HTTP turns for eight tickets")
    differences = [list(k) for k in sorted(before) if before[k] != after[k]]
    arms = (serial, owner, traced)
    inactive = [
        f
        for a in arms[:2]
        for f in a["frames"]
        if f["request_id"] and f["output_tokens"]
    ]
    frozen_rate = next(
        t["fused"]["correct_per_minute"]
        for t in frozen["trials"]
        if t["seed"] == traced["seed"]
    )
    reference_rate = max(frozen_rate, serial["trial"]["correct_per_minute"])
    wall = traced["trial"]["wall_s"]
    target_wall = traced["trial"]["jobs"] * 60 / (1.4 * reference_rate)
    required = max(0, wall - target_wall)
    valid = (
        all(
            a["warmup_passed"]
            and a["trial"]["passed"] == a["trial"]["jobs"] == 8
            and a["trial"]["clients"] == 4
            and a["timing"]["http_turns"] == 16
            and a["timing"]["normal_pressure"]
            and a["timing"]["strict_archive"]
            and a["timing"]["native_warmups"] == 1
            and a["timing"]["timed_warmups"] == 0
            and not a["outside_cpu"]["contended"]
            for a in arms
        )
        and all(
            f["verify_rounds"] is None and f["verify_trace_dropped"] == 0
            for f in inactive
        )
        and not differences
        and len({a["timing"]["root_tokens_reused"] for a in arms}) == 1
    )
    return dict(
        seed=traced["seed"],
        qualified_diagnostic=valid,
        changed_trace_turns=differences,
        frozen_correct_per_minute=frozen_rate,
        fresh_correct_per_minute=serial["trial"]["correct_per_minute"],
        trace_wall_change=wall / owner["trial"]["wall_s"] - 1,
        trace_p95_change_s=traced["trial"]["p95_job_s"]
        - owner["trial"]["p95_job_s"],
        target_wall_s=target_wall,
        wall_savings_needed=required,
        matching_window_covers_gap=observed["matching_wall_s"] >= required,
        **observed,
    )


def main():
    """Capture the registered opposite-order trials and preserve each verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build = Path(os.environ["EVON_LAYOUT_BUILD"])
    plan = json.loads((STUDY / "plan.json").read_bytes())
    previous, receipt = reviewed(gate.ROOT / plan["inputs"]["prior_owner"])
    frozen = json.loads(agent.CONTROL.read_bytes())
    archive = {
        p.name: digest(p) for p in (build / "bundle").iterdir() if p.is_file()
    }
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    host = hardware.identity()
    if (
        host != previous["hardware"]
        or host != frozen["hardware"]
        or archive != previous["bundle_files"]
        or fusion != receipt["inputs_sha256"]["fusion"]
    ):
        raise ValueError(
            "Reference Mac, Metal archive or fusion library differs"
        )
    report = dict(
        hardware=host,
        bundle_files=archive,
        fusion_sha256=fusion,
        worker_sha256=digest(build / "native/bin/nano"),
        source_sha256=gate.source_digest(),
        arms=[],
        comparisons=[],
        qualified_diagnostic=False,
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    verify_models(config.model_path("target"), config.model_path("draft"))
    agent.server = server
    for seed, order in (
        (1217, (http.CONTROL, http.OWNER_WARM, TRACE)),
        (28301, (TRACE, http.OWNER_WARM, http.CONTROL)),
    ):
        group = {}
        for profile in order:
            wait_idle()
            arm = dict(
                seed=seed, profile=profile, warmup_passed=None, outside_cpu={}
            )
            group[profile] = arm
            report["arms"].append(arm)
            checkpoint()
            try:
                http.run_arm(arm, build, frozen, checkpoint)
            except (ValueError, RuntimeError, OSError) as exc:
                arm["error"] = f"{type(exc).__name__}: {exc}"[:350]
                if memory.pressure() == 4:
                    checkpoint()
                    raise
            checkpoint()
        if any("error" in a for a in group.values()):
            result = dict(
                seed=seed, qualified_diagnostic=False, incomplete=True
            )
        else:
            try:
                result = compare(
                    group[http.CONTROL],
                    group[http.OWNER_WARM],
                    group[TRACE],
                    frozen,
                )
            except (KeyError, TypeError, ValueError) as exc:
                result = dict(
                    seed=seed, qualified_diagnostic=False, error=str(exc)
                )
        report["comparisons"].append(result)
        checkpoint()
    report["qualified_diagnostic"] = all(
        r["qualified_diagnostic"] for r in report["comparisons"]
    )
    checkpoint()


if __name__ == "__main__":
    main()
