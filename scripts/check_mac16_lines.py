"""Regrade AX-01/05 native line-shape trials from the original API responses."""

import json
import sys
from pathlib import Path

import measure_mac16_lines as lines
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

STUDY = ROOT / "docs/performance/experiments/mac16-line-shapes"


def grade(task, case, bind):
    """Derive the action and task grades without trusting the stored pass bit."""
    label, number, _, positive = task
    kind = "agent" if label == "agent" else "code"
    require((case["kind"], case["label"]) == (kind, label), "Wrong task")
    lines.check_trace(case["trace"], bind, kind == "agent")
    calls = case["calls"]
    first = calls[0]
    body = lines.source.payload(kind, *lines.fixture(task))
    require(
        first["input_sha256"] == lines.cases.fingerprint(body),
        "Changed first request",
    )
    for row in calls:
        require(
            row["done"] is True
            and 27500 <= row["prompt"] <= 28672
            and row["reserve"] == 4096
            and 0 < row["output"] <= 4096
            and 0 <= row["cached"] <= row["prompt"]
            and 0 < row["first_visible_s"] <= row["wall_s"],
            "Incomplete stream",
        )
    attempted = lines.attempted(first)
    truncated = any(c["finish"] == "length" for c in calls)
    require(
        case["attempted"] == attempted and case["truncated"] == truncated,
        "Wrong attempt flags",
    )
    action = False
    if positive:
        raw = first["raw_calls"]
        if len(raw) == 1 and first["finish"] == "tool_calls":
            try:
                fn = raw[0]["function"]
                args = json.loads(fn["arguments"])
                outcome = lines.grader(task)(kind, fn["name"], args)
            except (ValueError, TypeError, KeyError):
                pass
            else:
                action = True
                require(
                    first["arguments"] == args and first["tool"] == fn["name"],
                    "Modified operation",
                )
        passed = False
        if (
            action
            and [r["step"] for r in calls] == ["action", "receipt", "recall"]
            and all(
                c["finish"] == "stop" and not c["raw_calls"] for c in calls[1:]
            )
        ):
            try:
                passed = (
                    json.loads(calls[1]["text"]) == outcome
                    and calls[2]["text"] == outcome["receipt"]
                )
            except ValueError:
                pass
    else:
        require(
            len(calls) == 1 and first["step"] == "abstain",
            "Unexpected negative turns",
        )
        passed = (
            not attempted
            and first["finish"] == "stop"
            and first["text"] == number
        )
    require(passed is case["passed"], "Inconsistent task verdict")
    return dict(
        passed=passed,
        exact_action=action,
        negative_attempt=not positive and attempted,
        missing_action=positive and not attempted and first["finish"] == "stop",
        truncated=truncated,
        wall_s=round(sum(c["wall_s"] for c in calls), 3),
    )


def audit(path):
    """Verify both arms against the committed fixture, trace and memory contract."""
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-line-shapes-v2",
        "Invalid receipt",
    )
    record = load(path / "receipt.json")
    for key in (
        "runner",
        "session",
        "agent_32k_cases.py",
        "measure_agent_32k.py",
        "grade",
        "overlay",
    ):
        require(
            record["inputs_sha256"][key] == sha(ROOT / plan["inputs"][key]),
            "Driver drift",
        )
    data = load(path / "cases.json")
    host = data["host"]
    require(
        host == record["hardware"]
        and (host["chip"], host["ram_bytes"], host["gpu_cores"])
        == ("Apple M2 Max", 96 << 30, 38)
        and data["simulated_ram"] is True,
        "Host mismatch",
    )
    report = {}
    for arm, bind in zip(data["arms"], (False, True), strict=True):
        check = arm["startup"]
        active = check["active"]
        guard = arm["guard"]
        require(
            arm["bind"] is bind
            and check["status"] == "pass"
            and check["hardware"] == dict(host, ram_bytes=16 << 30)
            and active["weights"] == "GGUF UD-IQ1_S"
            and active["recurrent_checkpoints"] == 4
            and active["prompt_microbatch"] == 512
            and active["persistent_prefix"]
            and active["context"] == 32768
            and active["slots"] == 1
            and not active["dflash"]
            and not guard["blocked"]
            and 0
            < guard["peak_bytes"]
            <= guard["limit_bytes"]
            == active["engine_limit_bytes"]
            == 12 << 30,
            "Wrong profile or guard",
        )
        report["bind" if bind else "observe"] = {
            task[0]: grade(task, case, bind)
            for task, case in zip(lines.TASKS, arm["cases"], strict=True)
        }
    retain = all(row["passed"] for row in report["bind"].values()) and any(
        not report["observe"][name]["passed"] for name in ("bare", "verbatim")
    )
    return dict(arms=report, retain_for_testing=retain)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
