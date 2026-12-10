"""Run the full independent quality evaluators against the experimental argument policy."""

import argparse
import json
import sys
from pathlib import Path

import workload_lint
from compare_local import server
from measure_m2_agent import CONTROL
from perf_journal import save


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
    args = parser.parse_args()
    timing = json.loads(CONTROL.read_bytes())
    workload_lint.server = experimental_server
    report = workload_lint.measure(args, timing)
    rate, failures = workload_lint.inspect_workloads(report, timing)
    report.update(
        study_profile="argument-block",
        acceptance=dict(
            qualified=not failures, tokens_per_second=rate, failures=failures
        ),
    )
    save(args.evidence, report)
    print(
        f"Reviewed {len(failures)} release-floor failures; recurrent end-to-end {rate:.3f} tok/s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
