"""Compare Q4 sparse prompt execution using the unchanged 32K service tasks."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS, apply, fixture
from check_agent_32k import validate_case
from perf_journal import save, sha

from evoninfer import hardware, memory

ORDER = [(96, "control"), (96, "mma4"), (64, "mma4"), (64, "control")]
BUILDS = Path(".build/qsa-32k")


def short_fixture(kind):
    """Keep the record and question while removing unrelated repository rows."""
    messages, tools = fixture(kind)
    text = messages[1]["content"]
    start = text.index("\n# CI routing record")
    end = text.index("\n# services/", start)
    messages[1]["content"] = (
        "Repository snapshot"
        + text[start:end]
        + text[text.index("\nEnd of snapshot.") :]
    )
    return messages, tools


def run_task(client, kind, arm, persist, *, short=False):
    """Retain rejected replies and timing even when a subsequent check fails."""
    case = dict(kind=kind, passed=False, calls=[])
    arm["short" if short else "cases"].append(case)
    persist()
    last_request = {}
    ask = study.ask

    def capture(session, body, row):
        last_request.update(copy.deepcopy(body))
        text, calls = ask(session, body, row)
        if row["step"] != "action" and calls:
            row["unexpected_functions"] = [
                call["function"]["name"] for call in calls
            ]
        return text, calls

    try:
        if short:
            with (
                patch.object(study, "fixture", short_fixture),
                patch.object(study, "MIN_INPUT", 1),
            ):
                study.run_case(client, case, persist)
        else:
            with patch.object(study, "ask", capture):
                study.run_case(client, case, persist)
            validate_case(case)
    except Exception as exc:
        case.update(passed=False, error=str(exc)[:160])
    guard = (
        client.get("/nano/diagnostics")
        .raise_for_status()
        .json()["memory_guard"]
    )
    arm["guard"] = guard
    persist()
    print(
        arm["tier"],
        arm["variant"],
        "short" if short else "32K",
        kind,
        case["passed"],
        case.get("error", ""),
        [
            (r.get("prompt"), r.get("cached"), r.get("prefill_s"))
            for r in case["calls"]
        ],
        flush=True,
    )
    if guard["blocked"] or memory.pressure() != 1:
        raise RuntimeError("memory guard or system pressure")
    return last_request


def recompute(client, arm, request, persist):
    """Re-render the same Agent history under a fresh cache owner, after grading."""
    step = arm["cases"][0]["calls"][-1]["step"]
    if step not in ("receipt", "recall"):
        return
    row = arm["replay"] = dict(step=step, passed=False)
    try:
        text, calls = study.ask(
            client, dict(request, user="independent-replay"), row
        )
        row.update(
            answer=text[:256], tools=[c["function"]["name"] for c in calls]
        )
        expected = apply("agent", "read_ci_run", {"ticket": "CI-94217"})
        row["passed"] = (
            not calls
            and row["finish"] == "stop"
            and row["cached"] == 0
            and (
                json.loads(text) == expected
                if step == "receipt"
                else text == expected["receipt"]
            )
        )
    except Exception as exc:
        row["error"] = str(exc)[:160]
    arm["guard"] = (
        client.get("/nano/diagnostics")
        .raise_for_status()
        .json()["memory_guard"]
    )
    persist()
    print(
        "Independent replay",
        step,
        row["passed"],
        row.get("prompt"),
        row.get("cached"),
        flush=True,
    )
    if arm["guard"]["blocked"] or memory.pressure() != 1:
        raise RuntimeError("replay memory pressure")


def main(output):
    """Compare controls and candidates in reverse order between budgets."""
    host = hardware.identity()
    if output.exists() or (
        host["chip"],
        host["gpu_cores"],
        host["ram_bytes"],
    ) != ("Apple M2 Max", 38, 96 << 30):
        raise ValueError("Expected a fresh ledger on the reference M2 Max.")
    data = dict(schema="evoninfer.32k-qsa.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for tier, variant in ORDER:
        root = (BUILDS / variant).resolve()
        binary = root / "native/bin/nano"
        arm = dict(
            tier=tier,
            variant=variant,
            simulated_ram=tier != 96,
            worker=sha(binary),
            cases=[],
            short=[],
        )
        data["arms"].append(arm)
        persist()
        try:
            if memory.pressure() != 1:
                raise RuntimeError("pressure before startup")
            with (
                patch.dict(os.environ, NANOAGENT_BUILD=str(root)),
                study.server(tier, False, arm) as client,
            ):
                processes = subprocess.check_output(
                    ["ps", "-axo", "comm="], text=True
                ).splitlines()
                if not any(line.strip() == str(binary) for line in processes):
                    raise RuntimeError("selected worker is not running")
                arm["verified_process"] = True
                requests = {
                    kind: run_task(client, kind, arm, persist) for kind in KINDS
                }
                run_task(client, "agent", arm, persist, short=True)
                if tier == 96:
                    recompute(client, arm, requests["agent"], persist)
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print("Failed", tier, variant, arm["error"], flush=True)
        finally:
            persist()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
