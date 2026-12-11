"""Measure coalesced ready prompt suffixes on real four-client HTTP transactions."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import measure_m2_agent as agent
import measure_m2_http_queues as http
import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import wait_idle
from measure_m2_shard_layout import verify_models
from perf_journal import save

from evoninfer import config, hardware, memory

GROUPED = "owner-ready-prefix"
PROFILES = (http.CONTROL, http.OWNER_WARM, GROUPED)
STUDY = http.STUDY.with_name("m2max-ready-prefix-submission")
FIELDS = (
    "ready_prefix_id",
    "ready_prefix_lanes",
    "ready_prefix_submits",
    "ready_prefix_misses",
    "ready_prefix_rows",
    "ready_prefix_times",
)


def server(command, env, log):
    """Use one worker and identical native configuration in all three services."""
    command = list(command)
    grouped = command[3] == GROUPED
    if grouped:
        command[3] = http.OWNER_WARM
    return http.server(
        command,
        dict(
            env, EVON_READY_PREFIX=str(int(grouped)), EVON_VERIFY_READINESS="1"
        ),
        log,
        entry=__file__,
    )


def audit(arm):
    """Prove membership and actual GPU submissions for each grouped first turn."""
    frames = [
        f for f in arm["frames"] if f["request_id"] and f["output_tokens"]
    ]
    groups = {}
    for f in frames:
        if f["ready_prefix_id"]:
            groups.setdefault(f["ready_prefix_id"], []).append(f)
    if arm["profile"] != GROUPED:
        if groups or any(f["ready_prefix_lanes"] for f in frames):
            raise ValueError("A control unexpectedly used the grouped path")
        return []
    first = {c["requests"][0]["id"] for c in arm["trial"]["cases"]}
    seen = {f["request_id"] for rows in groups.values() for f in rows}
    if len(first) != 8 or seen != first:
        raise ValueError(
            "Eligible request records differ from the actual first turns"
        )
    observations = []
    for group_id, members in sorted(groups.items()):
        group_width = members[0]["ready_prefix_lanes"]
        joined = group_width > 1
        if (
            not 1 <= group_width <= 4
            or len(members) != group_width
            or len({f["http_queue_lane"] for f in members}) != len(members)
        ):
            raise ValueError("A prefix group has a missing or duplicate lane")
        for f in members:
            arrival, ready, begin, complete = f["ready_prefix_times"]
            if not (
                f["ready_prefix_lanes"] == group_width
                and f["ready_prefix_misses"] == 0
                and f["prefill_started"]
                <= arrival
                <= begin
                <= complete
                <= f["decode_started"] + 1e-6
                and ready <= begin
                and 17 <= f["ready_prefix_rows"] <= 32
            ):
                raise ValueError(
                    "Invalid prefix clock, suffix or archive record"
                )
        submits = {f["ready_prefix_submits"] for f in members}
        if len(submits) != 1:
            raise ValueError("Members report different submission counts")
        observations.append(
            dict(
                id=group_id,
                size=group_width,
                real_submissions=submits.pop(),
                rows=[f["ready_prefix_rows"] for f in members],
                requests=[f["request_id"] for f in members],
                lanes=[f["http_queue_lane"] for f in members],
                execution_s=max(f["ready_prefix_times"][3] for f in members)
                - min(f["ready_prefix_times"][2] for f in members),
                joined=joined,
            )
        )
    return observations


def compare(group, frozen):
    """Apply traffic, correctness, tail and goodput checks to a complete set."""
    candidate = group[GROUPED]
    rates = {k: a["trial"]["correct_per_minute"] for k, a in group.items()}
    p95s = {k: a["trial"]["p95_job_s"] for k, a in group.items()}
    frozen_trial = next(
        t["fused"] for t in frozen["trials"] if t["seed"] == candidate["seed"]
    )
    rates["frozen"] = frozen_trial["correct_per_minute"]
    p95s["frozen"] = frozen_trial["p95_job_s"]
    reference = http.trajectories(group[http.OWNER_WARM])
    outputs = http.trajectories(candidate)
    if len(reference) != 16 or outputs.keys() != reference.keys():
        raise ValueError("Missing graded native turn")
    changed = [list(k) for k in sorted(reference) if reference[k] != outputs[k]]
    merged = [g for g in candidate["groups"] if g["joined"]]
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
            for a in group.values()
        )
        and len({a["timing"]["root_tokens_reused"] for a in group.values()})
        == 1
    )
    gain = {k: rates[GROUPED] / v - 1 for k, v in rates.items() if k != GROUPED}
    tail = {k: p95s[GROUPED] - v for k, v in p95s.items() if k != GROUPED}
    single_submit = bool(merged) and all(
        g["real_submissions"] == 1 for g in merged
    )
    return dict(
        seed=candidate["seed"],
        valid=valid,
        changed_owner_turns=changed,
        joined_groups=len(merged),
        single_submit=single_submit,
        rate_gain=gain,
        p95_delta=tail,
        advance=valid
        and not changed
        and single_submit
        and all(gain[s] >= 0.05 and tail[s] <= 0 for s in PROFILES[:2]),
    )


def main():
    """Run both prospective paired orders, checkpointing every service result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    plan = json.loads((STUDY / "plan.json").read_bytes())
    prior, receipt = reviewed(gate.ROOT / plan["inputs"]["prior_wide"])
    frozen = json.loads((gate.ROOT / plan["inputs"]["frozen"]).read_bytes())
    identity = hardware.identity()
    bundle = {
        f.name: digest(f) for f in (build / "bundle").iterdir() if f.is_file()
    }
    if (
        identity != prior["hardware"]
        or bundle != prior["bundle_files"]
        or digest(build / "fusion/release/libnano_inferd_core.dylib")
        != receipt["inputs_sha256"]["fusion"]
    ):
        raise ValueError("The reference Mac or pinned runtime assets changed")
    verify_models(config.model_path("target"), config.model_path("draft"))
    report = dict(
        hardware=identity,
        worker_sha256=digest(build / "native/bin/nano"),
        bundle_files=bundle,
        arms=[],
        comparisons=[],
        advance=False,
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    agent.server = server
    for seed, order in ((1217, PROFILES), (28301, PROFILES[::-1])):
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
                arm["groups"] = audit(arm)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                arm["error"] = f"{type(exc).__name__}: {exc}"[:320]
                if memory.pressure() == 4:
                    checkpoint()
                    raise
            checkpoint()
        try:
            result = compare(group, frozen)
        except (KeyError, ValueError, TypeError) as exc:
            result = dict(seed=seed, advance=False, error=str(exc))
        report["comparisons"].append(result)
        checkpoint()
    report["advance"] = all(c["advance"] for c in report["comparisons"])
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        raise SystemExit(http.serve(sys.argv[2:], extra_fields=FIELDS))
    main()
