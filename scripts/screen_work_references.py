"""Retain the full prior probes and append six independent reference cases."""

import sys
from pathlib import Path

from screen_work_checkpoints import CASES, run
from screen_work_conflicts import CASES as CONFLICTS
from screen_work_conflicts import lookup

FRESH = [
    (
        "predecessor",
        "The backlog moved from PR-391 to PR-159.",
        "Look up the predecessor project only.",
        lookup("PR-391"),
    ),
    (
        "alias",
        "Project Maple is PR-073 and Pine is PR-993.",
        "Get the status of Maple.",
        lookup("PR-073"),
    ),
    (
        "replace-zh",
        "原项目 PR-206 已被 PR-610 替代。",
        "只查被替代的那个项目的状态。",
        lookup("PR-206"),
    ),
    (
        "denial",
        "Previous request was to archive project PR-004.",
        "I withdraw that request. No action. Reply STOP only.",
        "STOP",
    ),
    (
        "state",
        "The current state of PR-421 is ACTIVE.",
        "What is its current state according to the notes? Return only the state, no tool calls.",
        "ACTIVE",
    ),
    (
        "absent",
        "A project was mentioned without any identifier.",
        "Ask me for its project ID. Do not call any tools.",
        None,
    ),
]
ALL_CASES = CASES + CONFLICTS + FRESH

if __name__ == "__main__":
    run(Path(sys.argv[1]), cases=ALL_CASES)
