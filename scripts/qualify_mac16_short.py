"""Enforce short-action throughput and host-load limits independently."""

import argparse
from pathlib import Path

from check_mac16_short import audit


def failures(report):
    """Never allow a fast job or a busy interval to mask a missed target."""
    missed = []
    if not 0 <= report["host_busy"] <= 0.60:
        missed.append("host load")
    for kind in ("agent", "code"):
        task = report["tasks"][kind]
        if (
            task["new_input"] != 1024
            or not 0 < task["action_s"] < task["output"] / 30
        ):
            missed.append(kind)
    return missed


def main():
    """Regrade the source ledger and fail even when only one job is slow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    report = audit(args.attempt.resolve())
    print(f"Host busy {report['host_busy']:.1%}")
    for kind, task in report["tasks"].items():
        print(
            f"{kind} · {task['action_s']:.3f} s · {task['output']} output tokens · {task['output_per_s']:.2f} tok/s"
        )
    missed = failures(report)
    if missed:
        raise SystemExit("Short action gate failed for " + ", ".join(missed))


if __name__ == "__main__":
    main()
