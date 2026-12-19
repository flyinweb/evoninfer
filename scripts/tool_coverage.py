"""Bound what selecting among existing first calls could possibly recover."""

import argparse
import json
from collections import Counter
from pathlib import Path

import tool_accuracy as gate
import tool_qualification as policy
from check_agent_32k import require
from compare_tool_calls import regrade
from perf_journal import load, sha


def coverage(arms):
    """Report a hindsight bound only. Never generate or select a response."""
    require(len(arms) >= 2, "Need at least two distinct runs")
    first = next(iter(arms.values()))
    require(
        first and all(first.keys() == arm.keys() for arm in arms.values()),
        "Different cohorts",
    )
    failed = {}
    solved_by = Counter()
    unique = {name: [] for name in arms}
    for key in first:
        counts = Counter(arm[key] for arm in arms.values())
        passes = counts["pass"]
        solved_by[passes] += 1
        if not passes:
            failed[key] = dict(counts)
        elif passes == 1:
            winner = next(
                name for name, arm in arms.items() if arm[key] == "pass"
            )
            unique[winner].append(key)
    return dict(
        cohort_size=len(first),
        passed_by_arm={
            name: sum(result == "pass" for result in arm.values())
            for name, arm in arms.items()
        },
        passed_by_n_arms=dict(sorted(solved_by.items())),
        passed_by_only_one=unique,
        never_passed=failed,
        hindsight_upper_bound=len(first) - len(failed),
    )


def reviewed(paths):
    """Reject incomplete, duplicate and unreviewed ledgers before comparison."""
    arms = {}
    seen = set()
    expected = gate.cohort()
    for path in paths:
        study = path.parent.parent
        review = load(study / "review.json")
        digest = sha(path / "cases.json")
        require(
            path.parent.name == "attempts"
            and review["attempts"].get(path.name) == sha(path / "receipt.json")
            and digest not in seen,
            "Unreviewed or duplicate run",
        )
        seen.add(digest)
        label = f"{study.name}/{path.name}"
        require(label not in arms, "Duplicate arm name")
        arms[label] = regrade(path, expected)
    report = coverage(arms)
    report["minimum_more_cases_needed"] = max(
        0, policy.MINIMUM - report["hindsight_upper_bound"]
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path, nargs="+")
    print(json.dumps(reviewed(parser.parse_args().attempts), indent=2))
