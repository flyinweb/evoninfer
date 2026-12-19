"""Verify Q4 restores and both IQ2 whitespace policies in the same sweep."""

from pathlib import Path
from unittest.mock import patch

import check_agent_32k as grade
import measure_iq2_spacing as spacing
from agent_32k_cases import WINDOW
from check_agent_32k import REFERENCE, require, validate_arm, validate_case
from perf_journal import load, read_receipt, sha

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/qwen-iq2-spacing-matrix"
ATTEMPT = STUDY / "attempts/20261217T202230Z-572d3099"


def check_reader(measured, current):
    """Bind the historical replay and the structured-output revision separately."""
    require(
        measured
        == "5b30916ab3dfa709105dcad82868778099236df55250f8442efa46e4530a9a79"
        and current
        == "0490f87018656892af5a12cff6ed5bc3dd267ca5b1c70630e4bffb93311bd7ba",
        "Changed historical or current GGUF reader",
    )


def check_backend(measured, current):
    """Do not transfer older Q4 timings to a schema-aware Metal backend."""
    require(
        measured
        == "c72cbc9b56dc001e4a3f7e9dbe034db6899628dbbe90b9c55d12c7eabb3ec6de"
        and current
        == "8494620eb9953baf33a8dc17d5c3de1524a5e4bf4637b1b23fc92a50b14c3ea4",
        "Changed historical or current Metal backend",
    )


def reviewed():
    """Bind the matrix to its review, hardware, executable driver and grader."""
    plan = load(STUDY / "plan.json")
    status, digest = read_receipt(ATTEMPT, plan, sha(STUDY / "plan.json"))
    receipt = load(ATTEMPT / "receipt.json")
    data = load(ATTEMPT / "cases.json")
    check_backend(
        receipt["inputs_sha256"]["backend"],
        sha(ROOT / "src/evoninfer/engine/backend.py"),
    )
    check_reader(
        receipt["inputs_sha256"]["gguf.py"],
        sha(ROOT / "src/evoninfer/engine/gguf.py"),
    )
    require(
        status == "complete"
        and digest == sha(ATTEMPT / "cases.json")
        and load(STUDY / "review.json")["attempts"][ATTEMPT.name]
        == sha(ATTEMPT / "receipt.json")
        and data["host"] == receipt["hardware"]
        and plan["workload"] == "agent-code-32k-v1"
        and all(
            receipt["inputs_sha256"][key] == sha(ROOT / path)
            for key, path in plan["inputs"].items()
            if path.startswith("scripts/") or key == "restore"
        ),
        "Unbound 32K replay evidence",
    )
    return data


def check_spacing(arm):
    """Recompute both literal edit contracts and keep Agent free of extra text."""
    active = arm["startup"]["active"]
    require(
        active["prompt_microbatch"] == 256
        and active["ple_cache_mib"] == 64
        and active["recurrent_checkpoints"] == 2
        and active["kernel"] == "llama.cpp b13104 · Metal"
        and active["recirculation"] is False
        and active["compact_prefill"] is False,
        "Unexpected IQ2 reader",
    )
    agent, edit = arm["cases"]
    validate_case(agent)
    validate_case(edit)
    require(
        agent["calls"][0]["prompt"] == 27703,
        "Unexpected change to the IQ2 Agent prompt",
    )
    control = arm.get("indentation_control", {})
    require(
        control.get("kind") == "code" and control.get("policy") == "preserve",
        "Missing IQ2 full-line control",
    )
    expected = spacing.payload("code", *spacing.preserve_fixture("code"))
    with patch.object(grade, "apply", spacing.preserve_apply):
        grade.validate_turns(control, spacing.fingerprint(expected))


def check(data):
    """A warm response cannot replace a failed cold task, or vice versa."""
    host = data["host"]
    require(
        data["schema"] == "evoninfer.agent-code-32k.v1"
        and data["mode"] == "reference"
        and data["window"] == WINDOW
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and [(a["tier"], a["control"]) for a in data["arms"]] == REFERENCE,
        "Expected the original five-arm reference matrix",
    )
    for arm in data["arms"]:
        cases = validate_arm(arm, host)
        if arm["tier"] == 32:
            check_spacing(arm)
        for case in cases:
            first = case["calls"][0]
            require(first["cached"] == 0, "Expected a cold first prompt")
            draft = arm["tier"] >= 64 and not arm["control"]
            replays = case.get("replays", [])
            require(len(replays) == (2 if draft else 0), "Wrong replay count")
            if arm["tier"] < 64:
                # The independent five-arm gate also grades IQ1_S.
                continue
            validate_case(case)
            for replay in replays:
                require(replay["kind"] == case["kind"], "Wrong replay task")
                validate_case(replay)
                action = replay["calls"][0]
                require(
                    action["cached"] >= 24000
                    and action["prompt"] == first["prompt"],
                    "Expected the same long prompt and a verified restore",
                )


if __name__ == "__main__":
    try:
        check(reviewed())
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        raise SystemExit(str(exc)) from exc
    print(
        "Historical 32K replay before AX-09 admission changes. "
        "Q4 passed 6/6 cold and 8/8 warm tasks. IQ2 passed Agent and both edit contracts."
    )
