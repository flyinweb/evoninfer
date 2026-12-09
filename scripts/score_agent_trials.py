"""Pool four Mac CI-work-order trials against the published case fingerprints."""

import argparse
import json
import math
from pathlib import Path

REFERENCE = (
    Path(__file__).resolve().parents[1] / "docs/evidence/qualified-agents.json"
)


def pool_trials(trials, reference):
    """Validate all seeded inputs and pool completed jobs over total wall time."""
    expected = {trial["seed"]: trial["stock"] for trial in reference["trials"]}
    if len(trials) != len(expected) or {t["seed"] for t in trials} != set(
        expected
    ):
        raise ValueError("Provide one trial for every published seed")
    rows = []
    times = []
    passes = 0
    total_time = 0.0
    for trial in sorted(trials, key=lambda trial: trial["seed"]):
        control = expected[trial["seed"]]
        if any(
            trial[field] != control[field]
            for field in ("jobs", "clients", "reference_lines")
        ):
            raise ValueError(
                "The ticket count, clients and reference lines must match"
            )
        cases = sorted(trial["cases"], key=lambda case: case["index"])
        control_cases = sorted(control["cases"], key=lambda case: case["index"])
        if len(cases) != len(control_cases) or any(
            (case["index"], case["input_sha256"])
            != (other["index"], other["input_sha256"])
            for case, other in zip(cases, control_cases, strict=True)
        ):
            raise ValueError(
                f"Case fingerprints differ on seed {trial['seed']}"
            )
        if any(type(c["passed"]) is not bool for c in cases):
            raise ValueError(
                "Expected a boolean verdict for every requested ticket"
            )
        passed = sum(c["passed"] for c in cases)
        if passed != trial["passed"] or len(cases) != trial["jobs"]:
            raise ValueError(
                "The case grades do not agree with the trial totals"
            )
        seconds = trial["wall_s"]
        if (
            type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("Trial wall time must be finite and positive")
        case_times = [c["wall_s"] for c in cases]
        if any(
            type(t) not in (int, float)
            or not math.isfinite(t)
            or not 0 < t <= seconds
            for t in case_times
        ):
            raise ValueError(
                "Case durations must be positive and within the trial wall time"
            )
        times.extend(case_times)
        total_time += seconds
        passes += passed
        rows.append(
            {
                "seed": trial["seed"],
                "passed": passed,
                "wall_s": seconds,
                "cases": [
                    {
                        k: case[k]
                        for k in (
                            "index",
                            "input_sha256",
                            "passed",
                            "failure",
                            "wall_s",
                        )
                    }
                    for case in cases
                ],
            }
        )
    return {
        "passed": passes,
        "requested": len(times),
        "wall_s": total_time,
        "correct_per_minute": 60 * passes / total_time,
        "p95_job_s": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        "seeds": rows,
    }


def main():
    """Write the aggregate report for one runtime's complete Mac comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = pool_trials(
            [json.loads(path.read_text()) for path in args.trials],
            json.loads(REFERENCE.read_text()),
        )
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
