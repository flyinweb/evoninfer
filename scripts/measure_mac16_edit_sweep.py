"""AX-02/09. Cross the four-state readers on unseen edit positions and alternating tool sizes."""

import json
import os
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import agent_32k_cases as cases
import measure_agent_32k as study
import measure_mac16_checkpoints as probe
import measure_mac16_lines as lines
import measure_mac16_session as session
import screen_mac16
from build_interior_reader import DEST
from check_agent_32k import require
from measure_32k_branch import verify_worker
from perf_journal import ROOT, save, sha

from evoninfer import hardware, memory

STUDY = ROOT / "docs/performance/experiments/mac16-edit-sweep"
READERS = {"control": probe.DEST, "interior": DEST}
ORDER = ((0, "control"), (0, "interior"), (1, "interior"), (1, "control"))
PHASES = ("seed", "repeat", "early", "middle", "late")
POSITIONS = ((232, 342, 479), (251, 370, 448))
OPERANDS = (("7681", "6527", "5148", "8972"), ("9643", "7158", "4813", "6327"))


def operand(block, phase):
    """Each edited job requires a new answer, even for edits to earlier dependencies."""
    return OPERANDS[block][max(0, PHASES.index(phase) - 1)]


def fixture(kind, block, phase):
    """Move the target and accumulate changes to existing repository records."""
    early, middle, late = POSITIONS[block]
    value = operand(block, phase)
    if kind == "agent":
        messages, tools = session.fixture(kind, "fork")
        anchor = "\n# CI routing record"
        text = messages[1]["content"].replace("CI-94217", "CI-3" + value)
    else:
        messages, tools = lines.fixture(("bare", value, 0, True))
        anchor = "\n# services/billing/enforce.py"
        text = messages[1]["content"]
    start = text.index(anchor)
    end = text.index("\n# services/billing/rule_", start)
    target = text[start:end]
    text = text[:start] + text[end:]
    index = text.index(f"\n# services/billing/rule_{late:04d}.py")
    text = text[:index] + target + text[index:]
    for i, rule in enumerate((early, middle), 2):
        if PHASES.index(phase) >= i:
            old = f"build CI-{6000 + rule} |"
            require(text.count(old) == 1, "Missing dependency")
            text = text.replace(old, f"build CI-{7000 + rule} |")
    messages[1]["content"] = text
    return messages, tools


def grader(kind, block, phase):
    """Accept only the exact current operation and derive its receipt locally."""
    value = operand(block, phase)
    if kind == "code":
        return lines.grader(("bare", value, 0, True))

    def apply(kind, name, args):
        ticket = "CI-3" + value
        require(
            kind == "agent"
            and name == "read_ci_run"
            and args == {"ticket": ticket},
            "Wrong ticket",
        )
        return dict(status="passed", receipt=cases.sha(ticket)[:12])

    return apply


def payload(kind, messages, tools, phase):
    """Attach a deterministic validation log to large tool returns without changing the receipt."""
    if phase in ("repeat", "middle"):
        log = "".join(
            f"check {i:02d} passed for billing configuration and boundary tests\n"
            for i in range(36)
        )
        messages = [
            dict(
                m,
                content=json.dumps(
                    dict(json.loads(m["content"]), validation_log=log)
                ),
            )
            if m["role"] == "tool"
            else m
            for m in messages
        ]
    return session.payload(kind, messages, tools)


@contextmanager
def sample(row, pid, parent):
    """Observe combined worker and server accounting across all three requests."""
    samples = []
    stop = threading.Event()

    def read():
        host, rss = memory.usage_bytes(parent)
        child, worker = memory.usage_bytes(pid)
        if None not in (host, rss, child, worker):
            samples.append(max(host + child, rss + worker))

    def collect():
        while not stop.wait(0.01):
            read()

    thread = threading.Thread(target=collect, daemon=True)
    read()
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        read()
        row["memory"] = dict(
            samples=len(samples),
            peak=max(samples, default=0),
            before=samples[0] if samples else 0,
            after=samples[-1] if samples else 0,
        )


def run_arm(client, arm, trace, persist):
    """Require one private worker throughout the two sessions."""
    verify_worker(4)
    pid = (
        client.get("/nano/diagnostics").raise_for_status().json()["worker_pid"]
    )
    parent, binary = (
        subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "ppid=,comm="], text=True
        )
        .strip()
        .split(None, 1)
    )
    reader = READERS[arm["reader"]]
    require(
        Path(binary).resolve() == (reader / "llama-server").resolve(),
        "Unexpected worker path",
    )
    arm["implementation"] = sha(reader / "libllama-server-impl.dylib")
    block = arm["block"]
    ask = study.ask

    def capture(client, body, row):
        text, calls = ask(client, body, row)
        row.update(text=text, raw_calls=calls)
        return text, calls

    for kind in ("agent", "code") if block == 0 else ("code", "agent"):
        for phase in PHASES:
            before = probe.inspect(client, arm, 1)
            start = len(trace.read_text().splitlines())
            row = dict(kind=kind, phase=phase, passed=False, calls=[])
            arm["cases"].append(row)
            persist()
            try:
                with (
                    sample(row, pid, int(parent)),
                    patch.object(
                        study,
                        "fixture",
                        lambda name, p=phase: fixture(name, block, p),
                    ),
                    patch.object(study, "apply", grader(kind, block, phase)),
                    patch.object(
                        study,
                        "payload",
                        lambda *args, p=phase: payload(*args, p),
                    ),
                    patch.object(study, "ask", capture),
                ):
                    study.run_case(client, row, persist)
            except (ValueError, KeyError, TypeError) as exc:
                row.update(passed=False, error=str(exc)[:160])
            finally:
                row["trace"] = trace.read_text().splitlines()[start:]
                persist()
            after = probe.inspect(client, arm, 1)
            row["disk"] = {
                k: after[k] - before[k] for k in ("reads", "writes", "failures")
            }
            persist()
            require(
                row["memory"]["samples"] >= 2
                and 0 < row["memory"]["peak"] <= screen_mac16.LIMIT,
                "Memory sampling or budget failure",
            )
            require(
                row["calls"]
                and len(row["trace"]) == len(row["calls"])
                and all("raw_calls" in r for r in row["calls"]),
                "Missing response, token band or trace",
            )
            print(
                block,
                arm["reader"],
                kind,
                phase,
                row["passed"],
                row.get("error", ""),
                row["trace"][0],
                flush=True,
            )


def run(output):
    """Start each arm with a separate cache and record even partial failures."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["chip"], host["ram_bytes"], host["gpu_cores"])
        == ("Apple M2 Max", 96 << 30, 38),
        "Wrong host or output",
    )
    data = dict(host=host, simulated_ram=True, arms=[])

    def persist():
        save(output, data)

    for block, reader in ORDER:
        require(memory.pressure() == 1, "Pressure before start")
        arm = dict(block=block, reader=reader, cases=[])
        data["arms"].append(arm)
        persist()
        try:
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(
                    os.environ,
                    EVON_CHECKPOINT_TRACE=str(Path(tmp) / "trace"),
                    EVON_SWEEP_READER=reader,
                ),
                screen_mac16.server(
                    __file__, 16, False, arm, expected_draft=False
                ) as client,
            ):
                trace = Path(tmp) / "trace"
                trace.touch()
                run_arm(client, arm, trace, persist)
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        with patch.object(
            probe, "DEST", READERS[os.environ["EVON_SWEEP_READER"]]
        ):
            raise SystemExit(probe.worker())
    run(Path(sys.argv[1]))
