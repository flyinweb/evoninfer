"""Measure verified two-token tails in complete four-client HTTP tool jobs."""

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
from experiments import (
    terminal_pair_oracle,
    verified_argument,
    verified_terminal,
)
from experiments.host_load import wait_idle
from measure_m2_shard_layout import verify_models
from perf_journal import save

from evoninfer import config, hardware, memory

MARKER = "owner-terminal-marker"
PAIR = "owner-terminal-pair"
WIDE = "owner-wide-complete-tool"
ORDER = (http.CONTROL, http.OWNER_WARM, MARKER, PAIR)
STUDY = http.STUDY.with_name("m2max-http-terminal-pair")


def server(command, env, log, *, trace=False):
    """Use the identical binary, owner warmup and archive for the new policies."""
    command = list(command)
    profile = command[3]
    if profile in (MARKER, PAIR, WIDE):
        command[3] = http.OWNER_WARM
    env = dict(
        env,
        EVON_TERMINAL_POLICY=profile,
        EVON_VERIFY_READINESS="1" if trace else "0",
    )
    return http.server(command, env, log, entry=__file__)


def wide_shapes(arm, frames):
    """Bind measured target widths to the first HTTP turn of each ticket."""
    first = {case["requests"][0]["id"] for case in arm["trial"]["cases"]}
    complete = []
    wide = 0
    for frame in frames:
        rounds = frame["verify_rounds"]
        if (
            not isinstance(rounds, list)
            or len(rounds) != frame["speculative_batches"]
            or frame["verify_trace_dropped"]
        ):
            raise ValueError("A scored HTTP request lost verifier widths")
        wide += sum(r["rows"] > 32 for r in rounds)
        if (
            frame["request_id"] in first
            and len(rounds) == 1
            and not rounds[0]["pipeline"]
            and 33 <= rounds[0]["rows"] == frame["output_tokens"] <= 48
        ):
            complete.append(frame["request_id"])
    return dict(
        wide_forwards=wide,
        complete_first_turns=len(complete),
        all_first_turns=set(complete) == first
        and len(complete) == len(first) == 8,
    )


def compare(group, frozen, candidate_profile=PAIR):
    """Require matched quality, tail latency and a real short terminal forward."""
    marker, candidate = group[MARKER], group[candidate_profile]
    before, after = http.trajectories(marker), http.trajectories(candidate)
    if len(before) != 16 or before.keys() != after.keys():
        raise ValueError("Missing matched HTTP turns")
    changes = [list(k) for k in sorted(before) if before[k] != after[k]]
    by_profile = {}
    for profile, arm in group.items():
        frames = [
            f for f in arm["frames"] if f["request_id"] and f["output_tokens"]
        ]
        by_profile[profile] = {
            key: sum(f[key] for f in frames)
            for key in ("terminal_pairs", "terminal_accepted")
        }
        if candidate_profile == WIDE:
            by_profile[profile].update(wide_shapes(arm, frames))
    serial = group[http.CONTROL]
    base = {
        name: a["trial"]["correct_per_minute"]
        for name, a in group.items()
        if name != candidate_profile
    }
    base["frozen"] = next(
        t["fused"]["correct_per_minute"]
        for t in frozen["trials"]
        if t["seed"] == serial["seed"]
    )
    relative = {
        name: candidate["trial"]["correct_per_minute"] / rate - 1
        for name, rate in base.items()
    }
    p95 = {
        name: candidate["trial"]["p95_job_s"] - a["trial"]["p95_job_s"]
        for name, a in group.items()
        if name != candidate_profile
    }
    valid = all(
        arm["warmup_passed"]
        and arm["trial"]["passed"] == arm["trial"]["jobs"] == 8
        and arm["trial"]["clients"] == 4
        and arm["timing"]["http_turns"] == 16
        and arm["timing"]["normal_pressure"]
        and arm["timing"]["strict_archive"]
        and arm["timing"]["native_warmups"] == 1
        and arm["timing"]["timed_warmups"] == 0
        and not arm["outside_cpu"]["contended"]
        for arm in group.values()
    )
    valid = (
        valid
        and len({arm["timing"]["root_tokens_reused"] for arm in group.values()})
        == 1
    )
    if candidate_profile == WIDE:
        used = by_profile[WIDE]["all_first_turns"] and all(
            by_profile[p]["wide_forwards"] == 0 for p in ORDER[:-1]
        )
    else:
        used = by_profile[PAIR]["terminal_pairs"] > 0 and all(
            by_profile[p]["terminal_pairs"] == 0 for p in ORDER[:-1]
        )
    return dict(
        seed=serial["seed"],
        valid=valid,
        terminal_counters=by_profile,
        changed_marker_turns=changes,
        rate_change=relative,
        p95_change_s=p95,
        screen_passed=valid
        and used
        and not changes
        and all(
            relative[name] >= 0.05 and p95[name] <= 0 for name in ORDER[:2]
        ),
    )


def main():
    """Preserve every measured arm, followed by a separate greedy rollback oracle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oracle-only", action="store_true")
    mode.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    study, reference, candidate = STUDY, "readiness", PAIR
    if args.oracle_only:
        study, reference = (
            STUDY.with_name("m2max-terminal-pair-oracle-recovery"),
            "parent_pair",
        )
    elif args.wide:
        study, reference, candidate = (
            STUDY.with_name("m2max-http-wide-tool-hints"),
            "wide_oracle",
            WIDE,
        )
    plan = json.loads((study / "plan.json").read_bytes())
    prior, receipt = reviewed(gate.ROOT / plan["inputs"][reference])
    frozen = json.loads(agent.CONTROL.read_bytes())
    archive = {
        p.name: digest(p) for p in (build / "bundle").iterdir() if p.is_file()
    }
    host = hardware.identity()
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        host != prior["hardware"]
        or host != frozen["hardware"]
        or archive != prior["bundle_files"]
        or fusion != receipt["inputs_sha256"]["fusion"]
    ):
        raise ValueError("Reference Mac, archive or fusion library differs")
    report = dict(
        hardware=host,
        bundle_files=archive,
        fusion_sha256=fusion,
        worker_sha256=digest(build / "native/bin/nano"),
        source_sha256=gate.source_digest(),
        arms=[],
        comparisons=[],
        advance=False,
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    verify_models(config.model_path("target"), config.model_path("draft"))
    if args.oracle_only:
        if report["worker_sha256"] != receipt["inputs_sha256"]["worker"]:
            raise ValueError("Recovery must reuse the exact measured worker")
        wait_idle()
        terminal_pair_oracle.run(build, report, checkpoint)
        checkpoint()
        return
    if args.wide:
        if (
            prior.get("passed") is not True
            or report["worker_sha256"] != receipt["inputs_sha256"]["worker"]
        ):
            raise ValueError(
                "The measured wide worker must pass its two-worker oracle"
            )
        report["oracle"] = dict(
            passed=True, cases_sha256=receipt["case_sha256"]
        )
    agent.server = partial(server, trace=args.wide)
    sequence = (*ORDER[:-1], candidate)
    for seed, order in ((1217, sequence), (28301, sequence[::-1])):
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
            except (OSError, ValueError, RuntimeError) as exc:
                arm["error"] = f"{type(exc).__name__}: {exc}"[:350]
                if memory.pressure() == 4:
                    checkpoint()
                    raise
            checkpoint()
        try:
            result = compare(group, frozen, candidate)
        except (KeyError, TypeError, ValueError) as exc:
            result = dict(seed=seed, error=str(exc), screen_passed=False)
        report["comparisons"].append(result)
        checkpoint()
    if not args.wide:
        wait_idle()
        try:
            terminal_pair_oracle.run(build, report, checkpoint)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            report["oracle_error"] = f"{type(exc).__name__}: {exc}".replace(
                str(gate.ROOT), "<checkout>"
            )[:350]
    report["advance"] = report.get("oracle", {}).get("passed", False) and all(
        r["screen_passed"] for r in report["comparisons"]
    )
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        mode = os.environ["EVON_TERMINAL_POLICY"]
        policy = (
            partial(
                verified_terminal.install,
                mode in (PAIR, WIDE),
                whole=mode == WIDE,
            )
            if mode in (MARKER, PAIR, WIDE)
            else verified_argument.install
        )
        raise SystemExit(
            http.serve(
                sys.argv[2:], policy, ("terminal_pairs", "terminal_accepted")
            )
        )
    main()
