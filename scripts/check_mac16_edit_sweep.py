"""Regrade the two edit-position blocks from their frozen raw requests and native traces."""

import json
import sys
from pathlib import Path

import measure_mac16_edit_sweep as sweep
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_mac16_checkpoints import trace
from perf_journal import ROOT, load, read_plan, read_receipt, sha

LIB = "libllama-server-impl.dylib"


def replay(row, block, *, payload=sweep.payload):
    """Reconstruct all sent messages, including the exact tool log, before grading."""
    kind, phase = row["kind"], row["phase"]
    messages, tools = sweep.fixture(kind, block, phase)
    calls = row["calls"]
    require(1 <= len(calls) <= 3, "Unexpected call count")
    events = []
    for index, (call, line) in enumerate(zip(calls, row["trace"], strict=True)):
        require(
            call["step"] == ("action", "receipt", "recall")[index]
            and call["done"] is True
            and 27500 <= call["prompt"] <= 28672
            and call["reserve"] == 4096
            and 0 < call["output"] <= 4096
            and 0 < call["first_visible_s"] <= call["wall_s"],
            "Invalid turn",
        )
        events.append(trace(call, line))
    outcome = None
    correct = False
    for index, call in enumerate(calls):
        body = payload(kind, messages, tools, phase)
        require(fingerprint(body) == call["input_sha256"], "Request drift")
        raw = call["raw_calls"]
        text = call["text"]
        valid = False
        try:
            if index == 0 and len(raw) == 1 and call["finish"] == "tool_calls":
                fn = raw[0]["function"]
                outcome = sweep.grader(kind, block, phase)(
                    kind, fn["name"], json.loads(fn["arguments"])
                )
                messages.extend(
                    [
                        dict(role="assistant", content=text, tool_calls=raw),
                        dict(
                            role="tool",
                            tool_call_id=raw[0]["id"],
                            name=fn["name"],
                            content=json.dumps(outcome),
                        ),
                    ]
                )
                valid = True
            elif index == 1 and not raw and call["finish"] == "stop":
                valid = json.loads(text) == outcome
                messages.extend(
                    [
                        dict(role="assistant", content=text),
                        dict(
                            role="user",
                            content="Repeat only the receipt string from the last tool result. No quotes or formatting. Do not call any tool.",
                        ),
                    ]
                )
            elif index == 2 and not raw and call["finish"] == "stop":
                valid = text == outcome["receipt"]
                correct = valid
        except (KeyError, TypeError, ValueError):
            valid = False
        require(valid or index == len(calls) - 1, "Continuation after failure")
    require(
        correct is row["passed"] and correct == ("error" not in row),
        "Misgraded case",
    )
    sample = row["memory"]
    require(
        sample["samples"] >= 2
        and 0
        < min(sample["before"], sample["after"])
        <= max(sample["before"], sample["after"])
        <= sample["peak"]
        <= 12 << 30,
        "Invalid memory sample",
    )
    seed = phase == "seed"
    require(
        not seed or events[0]["common"] == -1 and calls[0]["cached"] == 0,
        "Unexpected seed hit",
    )
    return dict(
        passed=correct,
        first_correct=outcome is not None,
        fenced_receipt=len(calls) >= 2
        and calls[1]["text"].startswith(chr(96) * 3),
        missing=not sweep.lines.attempted(calls[0])
        and calls[0]["finish"] == "stop",
        truncated=any(c["finish"] == "length" for c in calls),
        prompt_hash=calls[0]["input_sha256"],
        common=events[0]["common"],
        cached=calls[0]["cached"],
        disk_ok=row["disk"] == dict(reads=0, writes=int(seed), failures=0),
        peak=sample["peak"],
        first_s=calls[0]["wall_s"],
        follow_s=sum(c["wall_s"] for c in calls[1:]),
        wall_s=sum(c["wall_s"] for c in calls),
        tokens=sum(c["output"] for c in calls),
    )


def rate(jobs):
    """Keep incomplete task intervals visible and ineligible."""
    tokens = sum(j["tokens"] for j in jobs)
    seconds = sum(j["wall_s"] for j in jobs)
    return dict(
        tokens=tokens,
        seconds=seconds,
        tok_s=tokens / seconds if all(j["passed"] for j in jobs) else None,
    )


def compare(control, candidate):
    """Never offset a failure in one workload by another workload's gain."""
    rows = []
    for a, b in zip(control, candidate, strict=True):
        require(a["prompt_hash"] == b["prompt_hash"], "Unmatched request")
        rows.append(b["cached"] - a["cached"])
    complete = all(j["passed"] and j["disk_ok"] for j in control + candidate)
    faster = rate(candidate[1:])["seconds"] < rate(control[1:])["seconds"]
    matched = all(
        a["common"] == b["common"]
        for a, b in zip(control, candidate, strict=True)
    )
    return dict(
        complete=complete,
        matched=matched,
        delta_cached=rows,
        continuous_faster=faster,
        retain=complete
        and matched
        and faster
        and min(rows) >= 0
        and rows[-1] >= 8192,
    )


def audit(path):
    """Verify both reader digests, ordering, hardware and per-call evidence offline."""
    plan = read_plan(sweep.STUDY)
    status, digest = read_receipt(path, plan, sha(sweep.STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-edit-sweep-v1",
        "Invalid receipt",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for name in (
        "sweep",
        "runner",
        "lines",
        "session",
        "audit",
        "grade",
        "agent_32k_cases.py",
        "measure_agent_32k.py",
        "control_receipt",
        "interior_receipt",
    ):
        require(
            sha(ROOT / plan["inputs"][name]) == inputs[name], "Driver drift"
        )
    data = load(path / "cases.json")
    host = data["host"]
    require(
        host == receipt["hardware"]
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and data["simulated_ram"] is True,
        "Host mismatch",
    )
    for key, value in inputs.items():
        if key.startswith("control-lib") and key != "control-" + LIB:
            require(
                inputs[key.removeprefix("control-")] == value,
                "Different dependencies",
            )
    report = {}
    pairs = {}
    for arm, (block, reader) in zip(data["arms"], sweep.ORDER, strict=True):
        old = load(ROOT / plan["inputs"][reader + "_receipt"])["inputs_sha256"]
        key = ("control-" if reader == "control" else "") + LIB
        require(
            arm["implementation"] == inputs[key] == old[LIB]
            and all(inputs[k] == old[k] for k in ("base1", "base2")),
            "Wrong implementation",
        )
        active = arm["startup"]["active"]
        guard = arm["guard"]
        require(
            (arm["block"], arm["reader"]) == (block, reader)
            and arm["startup"]["status"] == "pass"
            and arm["startup"]["hardware"] == dict(host, ram_bytes=16 << 30)
            and active["context"] == 32768
            and active["slots"] == 1
            and active["recurrent_checkpoints"] == 4
            and active["prompt_microbatch"] == 512
            and active["weights"] == "GGUF UD-IQ1_S"
            and not active["dflash"]
            and active["persistent_prefix"]
            and not guard["blocked"]
            and 0
            < guard["peak_bytes"]
            <= guard["limit_bytes"]
            == active["engine_limit_bytes"]
            == 12 << 30,
            "Profile drift",
        )
        kinds = ("agent", "code") if block == 0 else ("code", "agent")
        require(
            [(r["kind"], r["phase"]) for r in arm["cases"]]
            == [(k, p) for k in kinds for p in sweep.PHASES],
            "Wrong sequence",
        )
        for kind in kinds:
            jobs = [
                replay(row, block)
                for row in arm["cases"]
                if row["kind"] == kind
            ]
            group = report.setdefault(f"{block}-{kind}", {})
            group[reader] = dict(
                jobs=jobs, continuous=rate(jobs[1:]), including_seed=rate(jobs)
            )
            if len(group) == 2:
                pairs[f"{block}-{kind}"] = compare(
                    group["control"]["jobs"], group["interior"]["jobs"]
                )
    return dict(
        pairs=pairs,
        retain=all(p["retain"] for p in pairs.values()),
        results=report,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
