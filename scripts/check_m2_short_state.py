"""Verify repeated short Qwen forwards against their recorded M2 Max model states."""

import argparse
import math
import sys
from pathlib import Path

from check_m2_uplift import reviewed
from perf_journal import sha

WIDTHS = (8, 9, 12, 15, 16, 31)
PREFIX = 3237
ROOT = Path(__file__).resolve().parents[1]
ORACLE = (
    ROOT
    / "docs/performance/experiments/m2max-agent-kernel-profile/attempts/20261210T222842Z-a70c1c5a/cases.json"
)


def score(row):
    """Compare both the entire FP32 vocabulary and the actual greedy decision."""
    digest, selected = row["scores_sha256"], row["selected"]
    if len(digest) != 64 or not 0 <= selected < 248320:
        raise ValueError("Incomplete Qwen vocabulary")
    if (
        row["embedded"] != 1
        or row["archive_hits"] <= 0
        or row["archive_misses"]
    ):
        raise ValueError(
            "A measured forward did not activate the pinned Metal archive"
        )
    return digest, selected


def boundary(case, width):
    """Require complete target and draft state before and after one further token."""
    states = [case[name] for name in ("terminal_state", "continuation_state")]
    for i, state in enumerate(states):
        if (
            state["position"] != PREFIX + width + i
            or len(state["target"]) != 102
            or len(state["draft_physical_sha256"]) != 64
        ):
            raise ValueError(f"Incomplete native state at width {width}")
    return states, score(case["continuation"])


def check(report, receipt, oracle):
    """Recompute cross-worker parity, active selectors and declared oracle comparisons."""
    artifacts = receipt["inputs_sha256"]
    mode = "bounded" if "short_patch" in artifacts else "split_gate16"
    if (
        report["hardware"] != oracle["hardware"]
        or report["ticket_sha256"] != oracle["ticket_sha256"]
        or report["worker_sha256"] != artifacts["worker"]
        or report["archive_sha256"] != artifacts["archive"]
        or len(report["origin"]) != 2
    ):
        raise ValueError(
            "Changed machine, input, native worker, archive or origin"
        )
    for row, expected in zip(
        report["origin"], oracle["references"][:2], strict=True
    ):
        if any(
            row[k] != expected[k]
            for k in ("scores_sha256", "target_sha256", "draft_sha256")
        ):
            raise ValueError("Independent prefix checkpoint differs")
    arms = report["workers"]
    if [a[mode] for a in arms] != [False, True, True, False]:
        raise ValueError(
            "Two opposite-order pairs of independent workers are required"
        )
    cases = []
    for i, arm in enumerate(arms):
        if [c["width"] for c in arm["cases"]] != list(
            WIDTHS if i < 2 else reversed(WIDTHS)
        ):
            raise ValueError("Incomplete short continuation ladder")
        cases.append({c["width"]: c for c in arm["cases"]})
    failures = []
    for width in WIDTHS:
        eligible = 9 <= width <= 16
        digests, decisions, boundaries = set(), set(), []
        fingerprints = {group[width]["input_sha256"] for group in cases}
        if len(fingerprints) != 1 or len(fingerprints.pop()) != 64:
            raise ValueError(f"Native input mismatch at width {width}")
        for arm, group in zip(arms, cases, strict=True):
            case = group[width]
            trials = case["trials"]
            if [t["warmup"] for t in trials] != [True, False, False, False]:
                raise ValueError(f"Missing repeat or warmup at width {width}")
            observed = [score(t) for t in trials]
            counter = (
                "bounded_prefills"
                if mode == "bounded"
                else "split_gate16_calls"
            )
            if any(
                bool(t[counter]) != (arm[mode] and eligible)
                or t["direct"]
                or not math.isfinite(t["prefill_seconds"])
                or t["prefill_seconds"] <= 0
                for t in trials
            ):
                raise ValueError(
                    f"Wrong target path or missing interval at width {width}"
                )
            state = boundary(case, width)
            if arm[mode] or not eligible:
                digests.update(d for d, _ in observed)
                decisions.update(t for _, t in observed)
                boundaries.append(state)
            elif mode == "bounded":
                ref = case["separate_requests"]
                d, token = score(ref["second"])
                digests.add(d)
                decisions.add(token)
                boundaries.append(boundary(ref, width))
        if (
            len(digests) != 1
            or len(decisions) != 1
            or any(b != boundaries[0] for b in boundaries[1:])
        ):
            failures.append(
                f"{width} rows: {len(digests)} vocabulary digests, {len(decisions)} greedy choices, "
                f"subsequent state {'matches' if all(b == boundaries[0] for b in boundaries) else 'differs'}"
            )
    return failures


def main():
    """Validate reviewed evidence and, optionally, a particular on-disk build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    try:
        cases, receipt = reviewed(args.evidence)
        oracle, _ = reviewed(ORACLE)
        if receipt["inputs_sha256"]["oracle"] != sha(ORACLE):
            raise ValueError("Independent checkpoint ledger changed")
        if args.worker and sha(args.worker) != cases["worker_sha256"]:
            raise ValueError(
                "Local executable differs from the measured worker"
            )
        if (
            args.bundle
            and sha(args.bundle / "pipelines.metallib")
            != cases["archive_sha256"]
        ):
            raise ValueError(
                "Local pipeline archive differs from the measured archive"
            )
        problems = check(cases, receipt, oracle)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"Native continuation check failed: {exc}", file=sys.stderr)
        return 1
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(
        "Both workers reproduced all six continuation widths and subsequent target and draft state."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
