"""AX-02/11. Observe native prefix loss across edits, worker restarts and key rotation."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import measure_agent_32k as study
import measure_mac16_lines as lines
import measure_mac16_session as session
import screen_mac16
from build_checkpoint_reader import DEST
from check_agent_32k import require
from measure_32k_branch import verify_worker
from perf_journal import ROOT, save

from evoninfer import config, hardware, memory

STUDY = ROOT / "docs/performance/experiments/mac16-checkpoint-trace"
PHASES = ("seed", "repeat", "fork", "restart", "rotated")


def code_task(phase):
    """Keep field shapes fixed across the edit and both cold comparisons."""
    return ("bare", "8275" if phase in PHASES[:2] else "5364", 0, True)


def fixture(kind, phase):
    """Create the same input for the fork, restart and alternate application."""
    if kind == "code":
        return lines.fixture(code_task(phase))
    return session.fixture(kind, phase)


def grader(kind, phase):
    """Grade the exact operand for the selected task."""
    if kind == "code":
        return lines.grader(code_task(phase))
    return session.grader(phase)


def parse(line):
    """Decode metadata captured before invalidation and the final logits adjustment."""
    counts = line.split()
    prompt, common, eligible, selected, past = map(int, counts[:5])
    states = [list(map(int, c.split(":"))) for c in counts[5:]]
    require(
        0 <= past <= eligible <= max(common, 0) <= prompt
        and common >= -1
        and len(states) <= 4
        and all(
            len(s) == 3 and 0 < s[0] <= 32768 and 0 <= s[1] <= s[2]
            for s in states
        ),
        "Invalid checkpoint counts",
    )
    require(
        selected == -1
        or any(s[0] == selected and past <= selected for s in states),
        "Missing selected checkpoint",
    )
    return dict(
        prompt=prompt,
        common=common,
        eligible=eligible,
        selected=selected,
        past=past,
        states=states,
    )


def worker():
    """Select the instrumented library only for this isolated child."""
    sys.argv.extend(["--gguf-prefill", "branch-32k"])
    with patch.object(config, "paged_dir", lambda *_: DEST):
        return study.worker()


def issue(owner, client):
    """Only the temporary owner issues keys. Credentials never enter the study ledger."""
    item = (
        owner.post("/nano/keys", json={"name": "Checkpoint fixture"})
        .raise_for_status()
        .json()
    )
    client.headers["Authorization"] = "Bearer " + item["key"]
    return item["id"]


def inspect(owner, data, starts):
    """Check the reader generation and guard before recording storage counters."""
    info = owner.get("/nano/diagnostics").raise_for_status().json()
    guard = data["guard"] = info["memory_guard"]
    require(
        info["worker_starts"] == starts
        and info["agent_prefix"]["enabled"]
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == screen_mac16.LIMIT
        and memory.pressure() == 1,
        "Wrong worker or pressure",
    )
    return info["agent_prefix"]


def rotate(owner, client, key, trace, kind, row):
    """Check the revoked application cannot even enter the worker."""
    owner.delete("/nano/keys/" + key).raise_for_status()
    before = trace.stat().st_size
    response = httpx.post(
        client.base_url.join("/v1/chat/completions"),
        headers={"Authorization": client.headers["Authorization"]},
        trust_env=False,
        timeout=90,
        json=session.payload(kind, *fixture(kind, "rotated")),
    )
    row["revoked_status"] = response.status_code
    row["revoked_trace_bytes"] = trace.stat().st_size - before
    require(
        response.status_code == 401 and row["revoked_trace_bytes"] == 0,
        "Revoked key reached inference",
    )
    return issue(owner, client)


def run(output):
    """Run both five-stage sessions with ephemeral application credentials."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["ram_bytes"], host["chip"], host["gpu_cores"])
        == (96 << 30, "Apple M2 Max", 38)
        and memory.pressure() == 1,
        "Wrong host, pressure or output",
    )
    data = dict(host=host, simulated_ram=True, cases=[])

    def persist():
        save(output, data)

    persist()
    try:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ, EVON_CHECKPOINT_TRACE=str(Path(tmp) / "trace")
            ),
            screen_mac16.server(
                __file__, 16, False, data, expected_draft=False
            ) as owner,
            httpx.Client(
                base_url=owner.base_url,
                headers={"X-Evoninfer-Trace": "on"},
                timeout=600,
                trust_env=False,
            ) as client,
        ):
            verify_worker(4)
            trace = Path(tmp) / "trace"
            trace.touch()
            starts = 1
            key = issue(owner, client)
            for kind in ("agent", "code"):
                for phase in PHASES:
                    row = dict(kind=kind, phase=phase, calls=[], passed=False)
                    data["cases"].append(row)
                    before = inspect(owner, data, starts)
                    if phase == "rotated":
                        key = rotate(owner, client, key, trace, kind, row)
                    if phase == "restart":
                        row["unloaded"] = (
                            owner.post("/nano/unload")
                            .raise_for_status()
                            .json()["unloaded"]
                        )
                        require(
                            row["unloaded"] is True, "Private unload failed"
                        )
                        starts += 1
                    start = len(trace.read_text().splitlines())
                    persist()
                    try:
                        with (
                            patch.object(
                                study,
                                "fixture",
                                lambda name, p=phase: fixture(name, p),
                            ),
                            patch.object(study, "payload", session.payload),
                            patch.object(study, "apply", grader(kind, phase)),
                        ):
                            study.run_case(client, row, persist)
                    except (ValueError, KeyError, TypeError) as exc:
                        row["error"] = str(exc)[:160]
                    finally:
                        row["trace"] = trace.read_text().splitlines()[start:]
                        persist()
                    after = inspect(owner, data, starts)
                    row["starts"] = starts
                    row["disk"] = {
                        k: after[k] - before[k]
                        for k in (
                            "reads",
                            "read_bytes",
                            "writes",
                            "write_bytes",
                            "failures",
                        )
                    }
                    persist()
                    if phase == "restart":
                        verify_worker(4)
                    require(
                        row["calls"]
                        and len(row["trace"]) == len(row["calls"])
                        and all("prompt" in r for r in row["calls"]),
                        "Missing trace or incomplete stream",
                    )
                    print(
                        kind,
                        phase,
                        row["passed"],
                        row.get("error", ""),
                        row["trace"][0],
                        row["disk"],
                        flush=True,
                    )
            owner.delete("/nano/keys/" + key).raise_for_status()
    finally:
        persist()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    run(Path(sys.argv[1]))
