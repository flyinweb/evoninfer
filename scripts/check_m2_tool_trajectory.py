"""Check repeated real tool frames and full-vocabulary equality on the bounded M2 worker."""

import argparse
import sys
from collections import Counter
from pathlib import Path

from check_m2_uplift import reviewed
from perf_journal import sha

ROOT = Path(__file__).resolve().parents[1]
CONTROL = (
    ROOT
    / "docs/performance/experiments/m2max-tool-readback-audit/attempts/20261210T234135Z-79df5d63/cases.json"
)


def check_frames(frames, terminal):
    """Require a working archive and actual bounded verification on the graded turns."""
    if len(frames) != terminal + 1:
        raise ValueError("Missing native frames")
    for index, frame in enumerate(frames):
        if (
            frame["embedded"] != 1
            or frame["archive_hits"] <= 0
            or frame["archive_misses"] != 0
            or frame["bounded_prefills"] != 0
            or (frame["bounded_verifies"] > 0) != (index > 0)
        ):
            raise ValueError(
                "Wrong archive or bounded path on the measured tool frame"
            )


def check(cases, state, original):
    """Recompute trajectory equality, independent readbacks and instrumented controls."""
    if (
        cases["hardware"] != state["hardware"]
        or cases["worker_sha256"] != state["worker_sha256"]
        or cases["ticket_sha256"] != original["ticket_sha256"]
        or not cases["graded_transaction"]
        or not cases["same_input_frames"]
        or cases["frames"] != original["frames"]
        or cases["exact_frame_sha256"] != original["exact_frame_sha256"]
        or cases["terminals"] != [1, 2]
        or len(cases["runs"]) != 9
    ):
        raise ValueError(
            "The model, graded transaction or exact native frames changed"
        )
    check_frames(cases["source_native_frames"], 2)
    outputs = [f["source_output_sha256"] for f in original["frames"]]
    unmodified = cases["unmodified_replays"]
    if [r["terminal"] for r in unmodified] != [2, 1, 1, 2]:
        raise ValueError("Four independent ordinary replays are required")
    for row in unmodified:
        i = row["terminal"]
        check_frames(row["native_frames"], i)
        if (
            not row["same_api_trajectory"]
            or row["output_sha256"] != outputs[: i + 1]
        ):
            raise ValueError(
                "An ordinary worker diverged on the native token sequence"
            )

    empty = [r for r in cases["runs"] if r["empty"]]
    if (
        len(empty) != 1
        or not empty[0]["profiled"]
        or any(empty[0]["counters"][k] for k in ("dispatches", "total_us"))
    ):
        raise ValueError("The empty decode control dispatched work")
    for phase, i in (("tool-call", 1), ("tool-result", 2)):
        rows = [
            r for r in cases["runs"] if r["phase"] == phase and not r["empty"]
        ]
        if Counter(r["profiled"] for r in rows) != {False: 2, True: 2}:
            raise ValueError(
                "Each phase needs two ordinary and two profiled readbacks"
            )
        for row in rows:
            check_frames(row["native_frames"], i)
            if (
                row["output_sha256"] != outputs[: i + 1]
                or row["first_different_output_token"] is not None
                or not row["same_api_trajectory"]
            ):
                raise ValueError("Score readback changed a generated sequence")
            if row["profiled"]:
                counters = row["counters"]
                if (
                    counters["dispatches"] <= 0
                    or counters["failed_dispatches"]
                    or counters["invalid_dispatches"]
                ):
                    raise ValueError("Missing complete hardware counters")
        for name in ("prefill", "final"):
            hashes = {r[name + "_scores_sha256"] for r in rows}
            deltas = [r["score_difference"][name] for r in rows]
            if (
                len(hashes) != 1
                or len(hashes.pop()) != 64
                or any(
                    d["changed_scores"]
                    or d["max_abs"] != 0
                    or d["rms"] != 0
                    or d["reference_top1"] != d["observed_top1"]
                    or d["observed_top1"] != deltas[0]["observed_top1"]
                    for d in deltas
                )
            ):
                raise ValueError(
                    f"The complete {phase} {name} vocabulary changed"
                )


def main():
    """Verify that the original controls and this exact numerical worker match both receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--state", required=True, type=Path)
    args = parser.parse_args()
    try:
        cases, receipt = reviewed(args.trajectory)
        state, _ = reviewed(args.state)
        control, _ = reviewed(CONTROL)
        inputs = receipt["inputs_sha256"]
        if (
            inputs["previous_audit"] != sha(CONTROL)
            or inputs["vector_reference"] != sha(args.state)
            or inputs["worker"] != state["worker_sha256"]
            or inputs["archive"] != state["archive_sha256"]
        ):
            raise ValueError(
                "Different recorded worker, archive or state oracle"
            )
        check(cases, state, control)
    except (KeyError, ValueError, OSError, TypeError, IndexError) as exc:
        print(f"Invalid real tool verification: {exc}", file=sys.stderr)
        return 1
    print(
        "All twelve replays reproduced the graded tool tokens. All eight score readbacks matched bit for bit."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
