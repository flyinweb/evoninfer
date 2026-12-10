"""Check repeatability of the M2 Max short-row gate from reviewed native state."""

import argparse
import sys
from pathlib import Path

from check_m2_uplift import reviewed
from perf_journal import sha

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "docs/performance/experiments"
CANDIDATE = (
    STUDIES
    / "m2max-hyper-gate-path/attempts/20261210T212129Z-3001d644/cases.json"
)
REFERENCE = (
    STUDIES
    / "m2max-eight-row-operators/attempts/20261210T211501Z-541ebd1d/cases.json"
)


def matches(a, b):
    """Compare the observable result and all persisted target and draft state."""
    keys = (
        "state",
        "tokens",
        "scores_sha256",
        "prefill_scores_sha256",
        "prefill_argmax",
    )
    return all(a[k] == b[k] for k in keys)


def check(report, reference, receipt):
    """Independently recompute comparisons without trusting the summary verdict."""
    if (
        report["hardware"] != reference["hardware"]
        or report["input_sha256"] != reference["input_sha256"]
        or report["native_sha256"]
        != receipt["inputs_sha256"]["candidate_worker"]
        or report["bundle_files"]["pipelines.metallib"]
        != receipt["inputs_sha256"]["candidate_library"]
        or report["bundle_files"]["manifest.json"]
        != receipt["inputs_sha256"]["candidate_manifest"]
    ):
        raise ValueError(
            "Reference input, hardware or measured artifact mismatch"
        )
    if [a["profile"] for a in report["arms"]] != [
        "original",
        "barrier",
        "vector",
        "vector",
        "barrier",
        "original",
    ]:
        raise ValueError("Missing or reordered independent workers")
    a, b = [arm for arm in report["arms"] if arm["profile"] == "vector"]
    split, split_repeat = [
        arm for arm in reference["arms"] if arm["profile"] == "hyper"
    ]
    if any(
        arm["origin"] != split["origin"]
        for arm in [*report["arms"], split_repeat]
    ):
        raise ValueError("Unequal origin before the continuation")
    origin = split["origin"]["state"]
    if len(origin["target"]) != 102 or len(split["origin"]["tokens"]) != 34:
        raise ValueError("Incomplete target or first tool response")
    expected = [(8, 0), (8, 1), (8, 4), (5, 0), (6, 0), (7, 0)]
    labels = {f"{width}/generated-{cap}" for width, cap in expected}
    if a["phases"].keys() != labels or b["phases"].keys() != labels:
        raise ValueError("Incomplete native width or generation ladder")
    for width, cap in expected:
        phase = f"generated-{cap}"
        key = f"{width}/{phase}"
        left, right = a["phases"][key], b["phases"][key]
        for point in (left, right):
            if (
                point["submitted"] != width
                or point["chunk_width"] != width
                or point["specialized_calls"] <= 0
                or point["prefill_forwards"] != 1
                or point["archive_misses"] != 0
                or len(point["tokens"]) != cap
                or point["state"]["position"]
                != origin["position"] + width + cap
                or point["state"]["target"].keys() != origin["target"].keys()
            ):
                raise ValueError(
                    f"Invalid input, dispatch or position at {key}"
                )
        if not matches(left, right):
            raise ValueError(
                f"Independent native states or scores differ at {key}"
            )
        if width == 8 and not all(
            matches(left, r["phases"][phase]) for r in (split, split_repeat)
        ):
            raise ValueError(
                f"Different result from the two four-row gate references at {key}"
            )


def main():
    """Optionally bind the reviewed record to a local worker and complete archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs="?", type=Path, default=CANDIDATE)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    try:
        report, receipt = reviewed(args.evidence)
        reference, _ = reviewed(REFERENCE)
        check(report, reference, receipt)
        if args.worker and sha(args.worker) != report["native_sha256"]:
            raise ValueError(
                "Local worker differs from the measured executable"
            )
        if (
            args.bundle
            and {p.name: sha(p) for p in args.bundle.iterdir() if p.is_file()}
            != report["bundle_files"]
        ):
            raise ValueError("Local archive differs from the measured bundle")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"Native gate-state check failed: {exc}", file=sys.stderr)
        return 1
    print(
        "Two vector workers matched all six boundaries and both eight-row reference runs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
