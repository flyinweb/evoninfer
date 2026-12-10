"""Find the first divergent API reply and account for generated tokens per ticket."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

from desktop_download import digest
from perf_journal import save
from site_peak import SEEDS, check_turns


def compare(report, control, candidate):
    """Compare paired, complete conversations using their captured API histories."""
    result = {}
    for seed in SEEDS:
        trials = []
        for profile in (control, candidate):
            arms = [
                arm
                for arm in report["arms"]
                if (arm["profile"], arm["seed"]) == (profile, seed)
            ]
            if len(arms) != 1 or not arms[0].get("trial"):
                raise ValueError(
                    f"Expected one complete {profile} trial for {seed}"
                )
            trials.append(arms[0]["trial"])
        reference, proposed = trials
        conditions = (
            "seed",
            "reasoning",
            "concurrency",
            "user_hint_width",
            "completed_turns_before_hint",
            "runbook_sha256",
            "response_contract",
            "first_tool_verify_cap",
            "same_tenant_across_seeds",
            "moe_mode",
        )
        if any(reference[k] != proposed[k] for k in conditions):
            raise ValueError(f"Different recurrent workload at seed {seed}")

        tickets = []
        first = None
        for a, b in zip(reference["cases"], proposed["cases"], strict=True):
            if a["ticket"] != b["ticket"]:
                raise ValueError(f"Unpaired ticket at seed {seed}")
            for case in (a, b):
                check_turns(case)
            differences = []
            for left, right in zip_longest(a["turns"], b["turns"]):
                if (
                    left
                    and right
                    and left["response_sha256"] == right["response_sha256"]
                ):
                    continue
                phase = (left or right)["phase"]
                differences.append(phase)
                if first is None:
                    first = dict(
                        ticket=a["ticket"],
                        phase=phase,
                        same_input_history=bool(
                            left
                            and right
                            and left["history_sha256"]
                            == right["history_sha256"]
                        ),
                    )
            values = {}
            for profile, case in ((control, a), (candidate, b)):
                turns = case["turns"]
                if any(type(t["reasoning_tokens"]) is not int for t in turns):
                    raise ValueError(
                        "The provider did not report reasoning token counts"
                    )
                completion = sum(t["completion_tokens"] for t in turns)
                reasoning = sum(t["reasoning_tokens"] for t in turns)
                if (
                    completion != case["output_tokens"]
                    or not 0 <= reasoning <= completion
                ):
                    raise ValueError("Invalid per-turn token accounting")
                values[profile] = dict(
                    passed=case["passed"],
                    output_tokens=completion,
                    reasoning_tokens=reasoning,
                    other_tokens=completion - reasoning,
                    wall_s=case["elapsed_s"],
                )
            tickets.append(
                dict(
                    ticket=a["ticket"],
                    different_replies=differences,
                    profiles=values,
                )
            )
        if len(tickets) != 16 or len({t["ticket"] for t in tickets}) != 16:
            raise ValueError(f"Expected 16 distinct tickets at seed {seed}")
        totals = {
            name: {
                field: sum(t["profiles"][name][field] for t in tickets)
                for field in (
                    "output_tokens",
                    "reasoning_tokens",
                    "other_tokens",
                )
            }
            for name in (control, candidate)
        }
        result[str(seed)] = dict(
            first_different_reply=first, totals=totals, tickets=tickets
        )
    return result


def main():
    """Write an auditable comparison without exporting private reasoning text."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.control == args.candidate:
        parser.error("Choose two distinct measured profiles")
    runs = compare(
        json.loads(args.ledger.read_bytes()), args.control, args.candidate
    )
    save(args.output, dict(source_sha256=digest(args.ledger), seeds=runs))


if __name__ == "__main__":
    main()
