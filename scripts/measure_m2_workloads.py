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
    parser.add_argument(
        "--vector-ledger",
        type=Path,
        help="Bind the numerical gate to its actual reviewed 64-ticket API worker",
    )
    args = parser.parse_args()
    timing = json.loads(CONTROL.read_bytes())
    name = "argument-block"
    if args.vector_ledger:
        api, receipt = reviewed(args.vector_ledger)
        vector = api["cohorts"]["pooled"]["vector"]
        if (
            receipt["inputs_sha256"]["control"] != sha(CONTROL)
            or api["hardware"] != timing["hardware"]
            or len(api["arms"]) != 16
            or vector["requested"] != 64
            or vector["gate_calls"] <= 0
        ):
            raise ValueError(
                "Incomplete or mismatched measured vector-gate service"
            )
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
        name = "argument-block-vector-gate"
    workload_lint.server = experimental_server
    report = workload_lint.measure(args, timing)
    rate, failures = workload_lint.inspect_workloads(report, timing)
    report.update(
        study_profile=name,
        acceptance=dict(
            qualified=not failures, tokens_per_second=rate, failures=failures
        ),
    )
    if args.vector_ledger:
        report["paired_api_sha256"] = sha(args.vector_ledger)
    save(args.evidence, report)
    print(
        f"Reviewed {len(failures)} release-floor failures; recurrent end-to-end {rate:.3f} tok/s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
