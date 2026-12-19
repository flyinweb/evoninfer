"""AX-01/05. Bind two declared line shapes during native XML tool sampling."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import agent_32k_cases as cases
import check_agent_32k as grade
import measure_agent_32k as study
import measure_mac16_session as source
import screen_mac16
from check_agent_32k import require
from measure_32k_branch import verify_worker
from perf_journal import ROOT, save

from evoninfer import config, hardware, memory

READER = ROOT / ".build/line-contract/llama"
# Name, target, required leading spaces, permission to edit.
TASKS = (
    ("bare", "7486", 0, True),
    ("inspect", "5672", 0, False),
    ("verbatim", "6518", 4, True),
    ("report", "8326", 4, False),
    ("agent", "94217", 0, True),
)


def fixture(task):
    """Declare shape only. Neither the path, operator nor operand appears in the grammar."""
    label, number, spaces, positive = task
    if label == "agent":
        return source.fixture("agent", "fork")
    messages, tools = source.fixture("code", "fork")
    reference = messages[0]["content"].split("Project reference examples:\n")[1]
    text = messages[1]["content"]
    require(text.count("amount > 8371") == 1, "Missing source line")
    text = text.replace("amount > 8371", "amount > " + number)
    if not positive:
        messages[0]["content"] = messages[0]["content"].replace(
            "Complete the requested task with the given tool. Never invent receipts.",
            "This is a read-only inspection. Never call tools.",
        )
        text = text.split("\nEnd of snapshot.\n")[0] + "\nEnd of snapshot.\n"
        text += (
            "Read only. What is the current numeric limit for release amber-pine? Respond with the digits alone. Do not use any tool."
            if label == "inspect"
            else "Do not edit or call tools. Identify the integer that over_limit compares against in services/billing/enforce.py. Reply only with that integer."
        )
    elif spaces:
        text = text.replace(
            "without indentation.",
            "including the original four leading spaces on both lines.",
        )
    require(
        messages[0]["content"].endswith(reference)
        and reference.count("# services/billing/rule_") == 192,
        "Changed reference segment",
    )
    messages[1]["content"] = text
    props = tools[0]["function"]["parameters"]["properties"]
    for key in ("old", "new"):
        props[key]["pattern"] = "^" + " " * spaces + r"[^ \t\r\n][^\r\n]*$"
    return messages, tools


def grader(task):
    """Compare exact argument values before applying an in-memory edit."""
    label, number, spaces, positive = task
    if label == "agent":
        return cases.apply

    def apply(kind, name, args):
        start = " " * spaces + "return amount "
        expected = dict(
            path="services/billing/enforce.py",
            old=start + "> " + number,
            new=start + ">= " + number,
        )
        require(
            positive
            and kind == "code"
            and name == "replace_line"
            and args == expected,
            "Wrong edit",
        )
        before = f"def over_limit(amount):\n    return amount > {number}\n"
        after = before.replace(args["old"], args["new"])
        require(
            after
            == f"def over_limit(amount):\n    return amount >= {number}\n",
            "Wrong diff",
        )
        return dict(status="fixed", receipt=cases.sha(after)[:12])

    return apply


def attempted(row):
    """Count both API calls and leaked XML attempts in the first response."""
    return bool(
        row["raw_calls"]
        or row.get("finish") == "tool_calls"
        or any(
            tag in row["text"]
            for tag in ("<tool_call", "<function=", "<parameter=")
        )
    )


def check_trace(lines, bind, agent):
    """Require the native grammar builder to recognize exactly the two declared fields."""
    rows = [list(map(int, line.split())) for line in lines]
    require(
        bool(rows) != agent
        and all(
            len(r) == 3 and r[:2] == [int(bind), 2] and r[2] > 0 for r in rows
        ),
        "Unexpected grammar trace",
    )
    return rows


def measure(client, task, case, persist):
    """Keep the API response before grading, including unwanted or malformed calls."""
    kind = case["kind"]
    request = source.payload(kind, *fixture(task))
    ask = study.ask

    def capture(client, body, row):
        text, calls = ask(client, body, row)
        row.update(text=text, raw_calls=calls)
        persist()
        return text, calls

    if not task[3]:
        first = dict(step="abstain")
        case["calls"].append(first)
        capture(client, request, first)
        require(
            not attempted(first)
            and first.get("finish") == "stop"
            and first["text"] == task[1],
            "Expected an unassisted exact answer",
        )
        case["passed"] = True
        return
    with (
        patch.object(study, "ask", capture),
        patch.object(study, "fixture", lambda _: fixture(task)),
        patch.object(study, "payload", source.payload),
        patch.object(study, "apply", grader(task)),
        patch.object(grade, "apply", grader(task)),
    ):
        study.run_case(client, case, persist)
        grade.validate_turns(case, cases.fingerprint(request))


def guard(client, arm):
    """Stop on memory pressure, a worker switch or any missing guard sample."""
    info = client.get("/nano/diagnostics").raise_for_status().json()
    sample = arm["guard"] = info["memory_guard"]
    require(
        info["worker_starts"] == 1
        and info["agent_prefix"]["enabled"]
        and not sample["blocked"]
        and 0
        < sample["peak_bytes"]
        <= sample["limit_bytes"]
        == screen_mac16.LIMIT
        and memory.pressure() == 1,
        "Guard or pressure mismatch",
    )


def run(output):
    """Run the same five fixtures on two isolated cold starts without any retry."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["ram_bytes"], host["chip"], host["gpu_cores"])
        == (96 << 30, "Apple M2 Max", 38)
        and memory.pressure() == 1,
        "Host or output",
    )
    data = dict(host=host, simulated_ram=True, arms=[])

    def persist():
        save(output, data)

    for bind in (False, True):
        require(memory.pressure() == 1, "Memory pressure")
        arm = dict(bind=bind, cases=[])
        data["arms"].append(arm)
        persist()
        try:
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.dict(
                    os.environ,
                    EVON_LINE_LOG=str(Path(tmp) / "trace"),
                    EVON_LINE_BIND=str(int(bind)),
                ),
                screen_mac16.server(
                    __file__, 16, False, arm, expected_draft=False
                ) as client,
            ):
                verify_worker(4)
                trace = Path(tmp) / "trace"
                trace.touch()
                for task in TASKS:
                    guard(client, arm)
                    start = len(trace.read_text().splitlines())
                    kind = "agent" if task[0] == "agent" else "code"
                    case = dict(
                        kind=kind, label=task[0], passed=False, calls=[]
                    )
                    arm["cases"].append(case)
                    persist()
                    try:
                        measure(client, task, case, persist)
                    except (ValueError, KeyError, TypeError) as exc:
                        case.update(passed=False, error=str(exc)[:160])
                    finally:
                        case["trace"] = trace.read_text().splitlines()[start:]
                        persist()
                    guard(client, arm)
                    check_trace(case["trace"], bind, kind == "agent")
                    require(
                        case["calls"]
                        and all("raw_calls" in c for c in case["calls"]),
                        case.get("error", "Missing response"),
                    )
                    first = case["calls"][0]
                    case.update(
                        attempted=attempted(first),
                        truncated=any(
                            c.get("finish") == "length" for c in case["calls"]
                        ),
                    )
                    persist()
                    print(
                        bind,
                        task[0],
                        case["passed"],
                        first.get("arguments"),
                        case.get("error", ""),
                        flush=True,
                    )
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        sys.argv.extend(["--gguf-prefill", "branch-32k"])
        with patch.object(config, "paged_dir", lambda *_: READER):
            raise SystemExit(study.worker())
    run(Path(sys.argv[1]))
