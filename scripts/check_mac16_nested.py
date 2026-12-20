"""Reconstruct AX-01/05 requests and grade exact values independently of format."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac16_nested as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_mac16_checkpoints import trace
from check_mac16_edit_sweep import LIB, rate
from perf_journal import ROOT, load, read_plan, read_receipt, sha

STUDY = ROOT / "docs/performance/experiments/mac16-nested"
ORDER = [
    (k, p) for k in ("agent", "code") for p in ("seed", "repeat", "negative")
]


def replay(row, strict):
    """Bind every submitted request and recompute the first terminal result."""
    kind, phase = row["kind"], row["phase"]
    body, expected = study.fixture(kind, phase)
    calls = row["calls"]
    steps = ("abstain",) if expected else study.STEPS
    require(1 <= len(calls) <= len(steps), "Unexpected number of turns")
    verdict = None
    common_prefix = []
    correct_tool = correct_arguments = structure = values = None
    for index, (call, line) in enumerate(zip(calls, row["trace"], strict=True)):
        require(verdict is None, "Continuation after terminal result")
        require(
            call["step"] == steps[index]
            and call["done"] is True
            and "stream_error" not in call
            and 27500 <= call["prompt"] <= 28672
            and call["reserve"] == 4096
            and 0 < call["output"] <= 4096
            and 0 < call["first_visible_s"] <= call["wall_s"]
            and call["input_sha256"] == fingerprint(body),
            "Turn or input drift",
        )
        event = trace(call, line)
        common_prefix.append(event["common"])
        if index == 0 and phase == "seed":
            require(
                event["common"] == -1 and call["cached"] == 0,
                "Unexpected cold reuse",
            )
        if call["step"] == "action":
            raw = call["raw_calls"]
            correct_tool = bool(
                len(raw) == 1
                and call["finish"] == "tool_calls"
                and raw[0]["function"]["name"]
                == ("read_ci_run" if kind == "agent" else "replace_line")
            )
        if call["step"] == "receipt":
            require(
                body["tool_choice"] == "none"
                and body.get("response_format")
                == (study.FORMAT if strict else None),
                "Receipt format drift",
            )
            structure = values = False
            if call["finish"] == "stop" and not study.base.lines.attempted(
                call
            ):
                current = json.loads(body["messages"][-1]["content"])["current"]
                try:
                    parsed = study.parse_args(call["text"])
                    # Compare canonical encodings to distinguish booleans from 0/1.
                    values = fingerprint(parsed) == fingerprint(current)
                    study.structured.verify(
                        dict(content=call["text"]), "stop", study.SCHEMA
                    )
                    structure = True
                except (ValueError, TypeError, RecursionError):
                    pass
        body, verdict = study.advance(kind, phase, body, call, strict, expected)
        if call["step"] == "action":
            correct_arguments = verdict is None
        if call["step"] == "receipt":
            require(
                (structure and values) == (verdict is None),
                "Mismatched receipt grade",
            )
    require(
        verdict is not None
        and verdict == row["verdict"]
        and row["passed"] is (verdict == "pass")
        and "error" not in row,
        "Incorrect terminal grade",
    )
    sample = row["memory"]
    require(
        sample["samples"] >= 2
        and 0
        < min(sample["before"], sample["after"])
        <= max(sample["before"], sample["after"])
        <= sample["peak"]
        <= 12 << 30,
        "Invalid samples",
    )
    return dict(
        phase=phase,
        verdict=verdict,
        passed=verdict == "pass",
        correct_tool=correct_tool,
        correct_arguments=correct_arguments,
        structure=structure,
        values=values,
        unwanted=sum(
            study.base.lines.attempted(c)
            for c in calls
            if c["step"] != "action"
        ),
        missing=expected is None and not study.base.lines.attempted(calls[0]),
        truncated=sum(c["finish"] == "length" for c in calls),
        initial=calls[0]["input_sha256"],
        first_s=calls[0]["wall_s"],
        follow_s=sum(c["wall_s"] for c in calls[1:]),
        common_prefix=common_prefix,
        cached=[c["cached"] for c in calls],
        tokens=sum(c["output"] for c in calls),
        wall_s=sum(c["wall_s"] for c in calls),
    )


def counts(groups):
    """Keep abstentions and failed jobs separate from first-call accuracy."""
    positives = [j for g in groups.values() for j in g["jobs"][:2]]
    negatives = [g["jobs"][2] for g in groups.values()]
    receipts = [j for j in positives if j["structure"] is not None]
    return dict(
        positive_jobs=len(positives),
        selected=sum(j["correct_tool"] for j in positives),
        wrong_tool=sum(j["verdict"] == "wrong_tool" for j in positives),
        wrong_arguments=sum(
            j["verdict"] == "wrong_arguments" for j in positives
        ),
        arguments=sum(j["correct_arguments"] for j in positives),
        missing=sum(j["missing"] for j in positives),
        receipts=len(receipts),
        well_formed=sum(j["structure"] for j in receipts),
        invalid_structure=sum(
            j["verdict"] == "invalid_structure" for j in receipts
        ),
        exact=sum(j["structure"] and j["values"] for j in receipts),
        stale_or_wrong=sum(
            j["structure"] and not j["values"] for j in receipts
        ),
        completed=sum(j["passed"] for j in positives),
        negatives=len(negatives),
        correct_negatives=sum(j["passed"] for j in negatives),
        raw_negative_calls=sum(j["unwanted"] for j in negatives),
        unwanted_followups=sum(j["unwanted"] for j in positives),
        truncated=sum(j["truncated"] for j in positives + negatives),
    )


def audit(path, *, directory=STUDY, workload="mac16-nested-v1"):
    """Check host, guard, trace reader and immutable inputs before comparing arms."""
    plan = read_plan(directory)
    status, _ = read_receipt(path, plan, sha(directory / "plan.json"))
    require(
        status == "complete" and plan["workload"] == workload,
        "Unsealed nested study",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "nested",
        "receipts",
        "session",
        "lines",
        "sweep",
        "audit",
        "agent_32k_cases.py",
        "control_receipt",
    ):
        require(
            sha(ROOT / plan["inputs"][key]) == inputs[key], "Fixture changed"
        )
    old = load(ROOT / plan["inputs"]["control_receipt"])["inputs_sha256"]
    data = load(path / "cases.json")
    host = data["host"]
    require(
        host == receipt["hardware"]
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and data["simulated_ram"] is True,
        "Wrong host",
    )
    results = {}
    for arm, strict in zip(data["arms"], (False, True), strict=True):
        guard = arm["guard"]
        start = arm["startup"]
        active = start["active"]
        require(
            arm["strict"] is strict
            and arm["implementation"] == inputs["control-" + LIB] == old[LIB]
            and all(inputs[k] == old[k] for k in ("base1", "base2"))
            and start["status"] == "pass"
            and start["hardware"] == dict(host, ram_bytes=16 << 30)
            and active["context"] == 32768
            and active["slots"] == 1
            and active["weights"] == "GGUF UD-IQ1_S"
            and not active["dflash"]
            and not guard["blocked"]
            and 0
            < guard["peak_bytes"]
            <= guard["limit_bytes"]
            == active["engine_limit_bytes"]
            == 12 << 30
            and [(r["kind"], r["phase"]) for r in arm["cases"]] == ORDER,
            "Unmatched reader, memory guard or order",
        )
        with (
            patch.object(study.sweep, "OPERANDS", study.OPERANDS),
            patch.object(study.sweep, "POSITIONS", study.POSITIONS),
            patch.object(study.base, "OPERANDS", study.OPERANDS),
        ):
            results["strict" if strict else "control"] = {
                k: dict(
                    jobs=[
                        replay(r, strict)
                        for r in arm["cases"]
                        if r["kind"] == k
                    ]
                )
                for k in ("agent", "code")
            }
    retain = True
    for kind in ("agent", "code"):
        groups = [results[label][kind] for label in ("control", "strict")]
        a, b = (g["jobs"] for g in groups)
        require(
            [j["initial"] for j in a] == [j["initial"] for j in b],
            "Initial request changed",
        )
        retain &= all(
            j["passed"]
            and not j["truncated"]
            and not j["unwanted"]
            and (j["phase"] == "negative" or j["cached"][1] >= 27000)
            for j in b
        )
        for start, label in enumerate(("including_seed", "late_edit")):
            rates = [rate(g["jobs"][start:2]) for g in groups]
            for g, value in zip(groups, rates, strict=True):
                g[label] = (
                    value
                    if all(r["tok_s"] is not None for r in rates)
                    else dict(value, tok_s=None)
                )
    return dict(
        retain=retain,
        results=results,
        counts={label: counts(r) for label, r in results.items()},
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
