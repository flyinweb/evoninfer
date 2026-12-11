"""Run the full independent quality evaluators against the experimental argument policy."""

import argparse
import json
import os
import sys
from pathlib import Path

import workload_lint
from check_m2_uplift import reviewed
from compare_local import server
from measure_m2_agent import CONTROL
from perf_journal import save, sha


def experimental_server(command, env, log):
    """Start the actual experimental API while retaining the standard graders."""
    if command[1:4] != ["-m", "evoninfer", "serve"]:
        raise ValueError("Unexpected quality-grader launch command")
    runner = Path(__file__).with_name("measure_m2_agent.py")
    return server(
        [
            sys.executable,
            str(runner),
            "--serve",
            "argument-block",
            *command[3:],
        ],
        env,
        log,
    )


def main():
    """Preserve full case-level evidence and the unmodified release-floor verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", dest="evidence", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bfcl-checkout", type=Path, required=True)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument(
        "--vector-ledger",
        type=Path,
        help="Bind the numerical gate to its actual reviewed 64-ticket API worker",
    )
    profiles.add_argument(
        "--bounded-ledger",
        type=Path,
        help="Use the exact worker and flags of a reviewed bounded-verification service crossover",
    )
    args = parser.parse_args()
    timing = json.loads(CONTROL.read_bytes())
    name = "argument-block"
    ledger = args.vector_ledger or args.bounded_ledger
    if ledger:
        for key in tuple(os.environ):
            if key.startswith("EVON_M2_"):
                del os.environ[key]
        api, receipt = reviewed(ledger)
        if (
            receipt["inputs_sha256"]["control"] != sha(CONTROL)
            or api["hardware"] != timing["hardware"]
            or len(api["arms"]) != 16
        ):
            raise ValueError("Incomplete or mismatched measured Qwen service")
        if args.bounded_ledger:
            from measure_m2_agent import summarize
            from measure_m2_bounded_service import bind_frames

            if (
                api["profile"] != "bounded"
                or api["cohorts"] != summarize(api["arms"], timing, "bounded")
                or api["cohorts"]["pooled"]["bounded"]["requested"] != 64
                or api["trajectory_sha256"]
                != receipt["inputs_sha256"]["trajectory"]
                or api["state_sha256"] != receipt["inputs_sha256"]["state"]
            ):
                raise ValueError(
                    "Incomplete or mismatched bounded-verifier service"
                )
            for arm in api["arms"]:
                recorded = arm["measured_frame_totals"]
                bind_frames(arm)
                if recorded != arm["measured_frame_totals"] or (
                    arm["profile"] == "bounded"
                    and recorded["bounded_verifies"] <= 0
                ):
                    raise ValueError(
                        "Invalid measured target-verification counters"
                    )
            os.environ["EVON_M2_BOUNDED_SHORT"] = "1"
            name = "argument-block-bounded-verify"
        else:
            vector = api["cohorts"]["pooled"]["vector"]
            if vector["requested"] != 64 or vector["gate_calls"] <= 0:
                raise ValueError("Missing measured vector gate executions")
            name = "argument-block-vector-gate"
        # Only the reference protocol and verified serving/fusion source are shared.
        # The selected worker and Metal files come from the actual API crossover.
        timing = {
            k: timing[k]
            for k in ("source_sha256", "fusion_sha256", "profile", "protocol")
        }
        timing.update(
            {k: api[k] for k in ("native_sha256", "bundle_files", "hardware")}
        )
        os.environ["EVON_M2_EIGHT_PATH"] = "vector"
    workload_lint.server = experimental_server
    report = workload_lint.measure(args, timing)
    rate, failures = workload_lint.inspect_workloads(report, timing)
    report.update(
        study_profile=name,
        acceptance=dict(
            qualified=not failures, tokens_per_second=rate, failures=failures
        ),
    )
    if ledger:
        report["paired_api_sha256"] = sha(ledger)
    save(args.evidence, report)
    print(
        f"Reviewed {len(failures)} release-floor failures; recurrent end-to-end {rate:.3f} tok/s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
