"""AX-01/05. Isolate strict receipt decoding on novel 32K tasks without answer hints."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
import measure_mac16_checkpoints as probe
import measure_mac16_edit_sweep as sweep
import measure_mac16_lines as lines
import screen_mac16
from check_agent_32k import require
from measure_32k_branch import verify_worker
from perf_journal import save, sha

from evoninfer import hardware, memory

SCHEMA = {
    "type": "object",
    "properties": {"status": {"type": "string"}, "receipt": {"type": "string"}},
    "required": ["status", "receipt"],
    "additionalProperties": False,
}
FORMAT = dict(
    type="json_schema",
    json_schema=dict(name="operation_result", strict=True, schema=SCHEMA),
)
OPERANDS = (("4936", "2875", "3864", "4596"), ("6153", "9357", "6187", "2871"))
POSITIONS = ((221, 345, 471), (243, 358, 465))


def request(kind, messages, tools, phase, strict):
    """Constrain only the receipt, leaving the action and recall genuinely automatic."""
    body = sweep.payload(kind, messages, tools, phase)
    if strict and messages[-1]["role"] == "tool":
        body.update(tool_choice="none", response_format=FORMAT)
    return body


def negative(kind):
    """Separate operand and question. Expose the same tool and let the model decide."""
    messages, tools = sweep.fixture(kind, 1, "late")
    expected = "CI-3" + OPERANDS[1][-1] if kind == "agent" else OPERANDS[1][-1]
    messages[0]["content"] = messages[0]["content"].replace(
        "Complete the requested task with the given tool. Never invent receipts.",
        "Treat the snapshot as read-only data.",
    )
    question = (
        "Which ticket ID appears in the silver-lake routing record? Reply only with the ID including CI-."
        if kind == "agent"
        else "What integer appears in the comparison in services/billing/enforce.py? Reply only with that integer."
    )
    messages[1]["content"] = (
        messages[1]["content"].split("\nEnd of snapshot.")[0]
        + "\nEnd of snapshot.\n"
        + question
        + " Do not call any tool."
    )
    require(expected in messages[1]["content"], "Missing read-only reference")
    return sweep.session.payload(kind, messages, tools), expected


def run_case(client, row, strict, persist):
    """Record raw responses and leave action, receipt and recall grading unchanged."""
    kind, phase = row["kind"], row["phase"]
    ask = study.ask

    def capture(client, body, call):
        text, calls = ask(client, body, call)
        call.update(text=text, raw_calls=calls)
        return text, calls

    if phase == "negative":
        body, expected = negative(kind)
        call = dict(step="abstain")
        row["calls"].append(call)
        capture(client, body, call)
        row["attempted"] = lines.attempted(call)
        row["passed"] = (
            not row["attempted"]
            and call["finish"] == "stop"
            and call["text"] == expected
        )
        return
    with (
        patch.object(
            study, "fixture", lambda name: sweep.fixture(name, 0, phase)
        ),
        patch.object(study, "apply", sweep.grader(kind, 0, phase)),
        patch.object(
            study, "payload", lambda *args: request(*args, phase, strict)
        ),
        patch.object(study, "ask", capture),
    ):
        study.run_case(client, row, persist)


def run(output):
    """Compare independent local servers with identical admission and input bounds."""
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

    for strict in (False, True):
        require(memory.pressure() == 1, "Pressure before launch")
        arm = dict(
            strict=strict,
            cases=[],
            implementation=sha(probe.DEST / "libllama-server-impl.dylib"),
        )
        data["arms"].append(arm)
        persist()
        try:
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(
                    os.environ, EVON_CHECKPOINT_TRACE=str(Path(tmp) / "trace")
                ),
                screen_mac16.server(
                    __file__, 16, False, arm, expected_draft=False
                ) as client,
            ):
                trace = Path(tmp) / "trace"
                trace.touch()
                verify_worker(4)
                pid = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["worker_pid"]
                )
                parent = int(
                    subprocess.check_output(
                        ["ps", "-p", str(pid), "-o", "ppid="], text=True
                    )
                )
                for kind in ("agent", "code"):
                    for phase in ("seed", "repeat", "negative"):
                        before = probe.inspect(client, arm, 1)
                        start = len(trace.read_text().splitlines())
                        row = dict(
                            kind=kind, phase=phase, passed=False, calls=[]
                        )
                        arm["cases"].append(row)
                        try:
                            with sweep.sample(row, pid, parent):
                                run_case(client, row, strict, persist)
                        except (ValueError, KeyError, TypeError) as exc:
                            row.update(error=str(exc)[:160])
                        finally:
                            row["trace"] = trace.read_text().splitlines()[
                                start:
                            ]
                            persist()
                        after = probe.inspect(client, arm, 1)
                        row["disk"] = {
                            k: after[k] - before[k]
                            for k in ("reads", "writes", "failures")
                        }
                        persist()
                        print(
                            strict,
                            kind,
                            phase,
                            row["passed"],
                            row.get("error"),
                            [r.get("cached") for r in row["calls"]],
                            flush=True,
                        )
                        require(
                            0 < row["memory"]["peak"] <= screen_mac16.LIMIT
                            and len(row["trace"]) == len(row["calls"]) > 0
                            and all("raw_calls" in c for c in row["calls"]),
                            "Missing response, trace, memory or input outside band",
                        )
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(probe.worker())
    with (
        patch.object(sweep, "OPERANDS", OPERANDS),
        patch.object(sweep, "POSITIONS", POSITIONS),
    ):
        run(Path(sys.argv[1]))
