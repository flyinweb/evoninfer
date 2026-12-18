"""Measure 32K re-prefill after editing the tail of a private Work prompt."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS, fixture, payload
from perf_journal import save

from evoninfer import hardware, memory

KEY = "private-32k-workspace"


def branch_fixture(kind, edited):
    """Split synthetic project instructions and files at a stable boundary."""
    messages, tools = fixture(kind)
    repo = messages[1]["content"]
    split = repo.index("# services/billing/rule_0064.py")
    # The frozen fixture contains only synthetic data. No production user
    # messages are ever copied into a system prompt.
    messages[0]["content"] += (
        "\nProject reference examples:\n"
        + repo[len("Repository snapshot\n") : split]
    )
    repo = "Repository snapshot\n" + repo[split:]
    if edited:
        before = "return amount > 1193"
        if repo.count(before) != 1:
            raise ValueError("Missing branch point")
        repo = repo.replace(before, "return amount > 2193")
    messages[1]["content"] = repo
    return messages, tools


def worker():
    """Only the isolated child can request a different recurrent state count."""
    from evoninfer.engine import gguf

    original = gguf.worker_command
    states = os.environ["STUDY_32K_STATES"]
    if states not in ("2", "4"):
        raise ValueError("Unknown state count")

    def command(*args):
        argv = original(*args)
        index = argv.index("--ctx-checkpoints") + 1
        if argv[index] != "2":
            raise ValueError("Reference limit changed")
        argv[index] = states
        return argv

    with patch.object(gguf, "worker_command", command):
        return study.worker()


def run_job(client, arm, kind, phase, persist):
    """Run a complete lookup or edit, then check the receipt and recall."""
    key = "independent-workspace" if phase == "isolated" else KEY
    case = dict(kind=kind, phase=phase, passed=False, calls=[])
    arm["cases"].append(case)
    persist()

    def scoped(*args):
        return dict(payload(*args), prompt_cache_key=key)

    def task(name):
        return branch_fixture(name, phase != "initial")

    try:
        with (
            patch.object(study, "fixture", task),
            patch.object(study, "payload", scoped),
        ):
            study.run_case(client, case, persist)
    except Exception as exc:
        case["error"] = str(exc)[:160]
    guard = (
        client.get("/nano/diagnostics")
        .raise_for_status()
        .json()["memory_guard"]
    )
    arm["guard"] = guard
    persist()
    print(
        arm["states"],
        kind,
        phase,
        case["passed"],
        case.get("error", ""),
        [
            (r.get("prompt"), r.get("cached"), r.get("prefill_s"))
            for r in case["calls"]
        ],
        flush=True,
    )
    if guard["blocked"] or memory.pressure() != 1:
        raise RuntimeError("Memory guard or system pressure")


def verify_worker(states):
    """Read arguments only for the reader launched by this study's child."""
    processes = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,comm="], text=True
    )
    rows = [
        line.split(None, 2) for line in processes.splitlines() if line.strip()
    ]
    children = {pid for pid, parent, _ in rows if parent == str(os.getpid())}
    workers = [
        pid
        for pid, parent, name in rows
        if parent in children and name.endswith("/llama-server")
    ]
    if len(workers) != 1:
        raise RuntimeError("Expected one reader owned by this run")
    args = subprocess.check_output(
        ["ps", "-ww", "-p", workers[0], "-o", "command="], text=True
    ).split()
    if (
        args[args.index("--ctx-checkpoints") + 1] != str(states)
        or args[args.index("--ctx-size") + 1] != "32768"
    ):
        raise RuntimeError("Reader settings not observed")


def main(output):
    """Run one cold and one edited task per fixture and measure state isolation."""
    host = hardware.identity()
    if output.exists() or (
        host["chip"],
        host["gpu_cores"],
        host["ram_bytes"],
    ) != ("Apple M2 Max", 38, 96 << 30):
        raise ValueError("Expected a new ledger on the reference Mac")
    data = dict(schema="evoninfer.32k-branch.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for states in (2, 4):
        arm = dict(
            states=states,
            tier=16,
            simulated_ram=True,
            experimental_window=True,
            cases=[],
        )
        data["arms"].append(arm)
        persist()
        try:
            if memory.pressure() != 1:
                raise RuntimeError("Pressure before startup")
            # Reuse the frozen private service harness. Point its --worker
            # subprocess at this module so only that process changes the cap.
            with (
                patch.object(study, "__file__", __file__),
                patch.dict(os.environ, STUDY_32K_STATES=str(states)),
                study.server(16, False, arm) as client,
            ):
                verify_worker(states)
                arm["verified_process"] = True
                for kind in KINDS:
                    for phase in ("initial", "edited"):
                        run_job(client, arm, kind, phase, persist)
                run_job(client, arm, "code", "isolated", persist)
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print("Failed", states, arm["error"], flush=True)
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker())
    main(Path(sys.argv[1]))
