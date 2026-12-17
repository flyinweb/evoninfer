"""Compare Metal batch sizes with an empty prompt cache on the frozen 32K tasks."""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS
from check_agent_32k import validate_arm, validate_case
from perf_journal import save

from evoninfer import hardware, memory, paged_model

BATCHES = (512, 1024, 2048)


def worker():
    """Change logical and physical batch sizes only in this study's subprocess."""
    width = int(os.environ["STUDY_PROMPT_WIDTH"])
    if width not in BATCHES:
        raise ValueError("Unexpected microbatch")
    select = paged_model.reader
    configure = paged_model.Reader.configure

    def reader(*args, **kwargs):
        choice = select(*args, **kwargs)
        if choice.variant != paged_model.VARIANT or choice.microbatch != 512:
            raise ValueError("Expected the reference IQ1_S reader")
        return dataclasses.replace(choice, microbatch=width)

    def command(self, argv):
        args = configure(self, argv)
        args[args.index("--batch-size") + 1] = str(width)
        return args

    with (
        patch.object(paged_model, "reader", reader),
        patch.object(paged_model.Reader, "configure", command),
    ):
        return study.worker()


def verify(width):
    """Verify both batch settings and the window on our private reader."""
    rows = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,comm="], text=True
    ).splitlines()
    processes = [line.split(None, 2) for line in rows if line.strip()]
    children = {
        pid for pid, parent, _ in processes if parent == str(os.getpid())
    }
    (worker_pid,) = [
        pid
        for pid, parent, command in processes
        if parent in children and command.endswith("/llama-server")
    ]
    args = subprocess.check_output(
        ["ps", "-ww", "-p", worker_pid, "-o", "command="], text=True
    ).split()
    for flag, value in (
        ("--batch-size", width),
        ("--ubatch-size", width),
        ("--ctx-size", 32768),
        ("--ctx-checkpoints", 2),
    ):
        if args[args.index(flag) + 1] != str(value):
            raise ValueError("Unexpected worker setting: " + flag)


def main(output):
    """Preserve every started task even on pressure or reader failure."""
    host = hardware.identity()
    if output.exists() or (
        host["chip"],
        host["gpu_cores"],
        host["ram_bytes"],
    ) != ("Apple M2 Max", 38, 96 << 30):
        raise ValueError("Expected a new ledger on the 96 GiB reference Mac")
    data = dict(schema="evoninfer.cold-32k.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for width in BATCHES:
        arm = dict(
            tier=16,
            control=width == 512,
            simulated_ram=True,
            experimental_window=True,
            width=width,
            cases=[],
        )
        data["arms"].append(arm)
        persist()
        try:
            if memory.pressure() != 1:
                raise ValueError("Memory pressure")
            with (
                patch.object(study, "__file__", __file__),
                patch.dict(os.environ, STUDY_PROMPT_WIDTH=str(width)),
                study.server(16, False, arm) as client,
            ):
                verify(width)
                arm["verified_process"] = True
                for kind in KINDS:
                    case = dict(kind=kind, passed=False, calls=[])
                    arm["cases"].append(case)
                    persist()
                    try:
                        study.run_case(client, case, persist)
                        validate_case(case)
                        if case["calls"][0]["cached"] != 0:
                            raise ValueError("Expected cold prompt")
                    except Exception as exc:
                        case.update(passed=False, error=str(exc)[:160])
                    arm["guard"] = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    persist()
                    print(
                        width,
                        kind,
                        case["passed"],
                        case.get("error", ""),
                        [c.get("prefill_s") for c in case["calls"]],
                        arm["guard"]["peak_bytes"] / (1 << 30),
                        flush=True,
                    )
                    if arm["guard"]["blocked"] or memory.pressure() != 1:
                        raise ValueError("Memory guard or system pressure")
                validate_arm(arm, host)
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print(width, arm["error"], flush=True)
            persist()
            if memory.pressure() != 1 or arm.get("guard", {}).get("blocked"):
                break


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker())
    main(Path(sys.argv[1]))
