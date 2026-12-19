"""Independently verify the AX-02/11 prefix tracing and key rotation ledger."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import check_agent_32k as grade
import measure_mac16_checkpoints as probe
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def trace(row, line):
    """Account for the one mandatory logits token on an exact full-prompt hit."""
    event = probe.parse(line)
    require(
        event["prompt"] == row["prompt"]
        and min(event["past"], event["prompt"] - 1) == row["cached"],
        "Native and API token counts disagree",
    )
    return event


def grade_job(row):
    """Validate the exact action, tool receipt and follow-up under the frozen task."""
    kind, phase = row["kind"], row["phase"]
    expected = fingerprint(
        probe.session.payload(kind, *probe.fixture(kind, phase))
    )
    events = [
        trace(call, line)
        for call, line in zip(row["calls"], row["trace"], strict=True)
    ]
    first = events[0]
    require(row["calls"][0]["input_sha256"] == expected, "Wrong request")
    cold = phase in ("seed", "rotated")
    disk = row["disk"]
    require(
        disk["failures"] == 0
        and disk["reads"] == int(phase == "restart")
        and disk["writes"] == int(cold)
        and (disk["read_bytes"] > 0) == (phase == "restart")
        and (disk["write_bytes"] > 0) == cold,
        "Unexpected disk behavior",
    )
    if cold:
        require(
            first["common"] == -1
            and first["past"] == 0
            and first["selected"] == -1,
            "Cross-scope reuse",
        )
    else:
        require(
            first["common"] >= first["eligible"] >= first["past"] > 0,
            "Missing eligible state",
        )
    if phase == "rotated":
        require(
            row["revoked_status"] == 401 and row["revoked_trace_bytes"] == 0,
            "Revocation failed",
        )
    if phase == "restart":
        require(row["unloaded"] is True, "Missing unload")
    if not row["passed"]:
        require("error" in row, "Missing failure")
        return dict(error=row["error"], admission=first)
    with patch.object(grade, "apply", probe.grader(kind, phase)):
        result = grade.validate_turns(row, expected)
    return dict(**result, admission=first)


def summarize(rows):
    """Require the exact phase order. Rejected jobs disqualify their time segments."""
    expected = [(k, p) for k in ("agent", "code") for p in probe.PHASES]
    require(
        [(r["kind"], r["phase"]) for r in rows] == expected,
        "Incomplete session",
    )
    starts = 1
    result = {}
    for kind in ("agent", "code"):
        subset = {r["phase"]: r for r in rows if r["kind"] == kind}
        jobs = {}
        for phase, row in subset.items():
            starts += int(phase == "restart")
            require(row["starts"] == starts, "Unexpected worker generation")
            jobs[phase] = grade_job(row)
        require(
            subset["seed"]["disk"]["write_bytes"]
            == subset["restart"]["disk"]["read_bytes"],
            "Wrong restore size",
        )
        rates = {}
        for label, phases in (
            ("continuous", ("repeat", "fork")),
            ("including_seed", ("seed", "repeat", "fork")),
        ):
            segment = [jobs[p] for p in phases]
            if any("error" in job for job in segment):
                rates[label] = None
                continue
            seconds = sum(job["wall_s"] for job in segment)
            tokens = sum(job["tokens"] for job in segment)
            rates[label] = dict(
                seconds=seconds, tokens=tokens, tok_s=tokens / seconds
            )
        fork = jobs["fork"]["admission"]
        result[kind] = dict(
            jobs=jobs,
            rates=rates,
            eligible_replayed=fork["eligible"] - fork["past"],
        )
    return dict(
        workloads=result,
        placement_candidate=all(
            v["eligible_replayed"] >= 4096 for v in result.values()
        ),
        complete_grades=all(r["passed"] for r in rows),
    )


def audit(path, study=probe.STUDY, workload="mac16-checkpoint-trace-v1"):
    """Bind the private worker receipt, driver, guard and both workload ledgers."""
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(
        status == "complete" and digest and plan["workload"] == workload,
        "Incomplete receipt",
    )
    receipt = load(path / "receipt.json")
    for key in (
        "overlay",
        "runner",
        "lines",
        "session",
        "grade",
        "agent_32k_cases.py",
        "measure_agent_32k.py",
    ):
        require(
            receipt["inputs_sha256"][key] == sha(ROOT / plan["inputs"][key]),
            "Driver drift",
        )
    data = load(path / "cases.json")
    host = data["host"]
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        host == receipt["hardware"]
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and data["simulated_ram"] is True
        and data["startup"]["hardware"] == dict(host, ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and active["recurrent_checkpoints"] == 4
        and active["prompt_microbatch"] == 512
        and active["persistent_prefix"]
        and active["context"] == 32768
        and active["slots"] == 1
        and active["weights"] == "GGUF UD-IQ1_S"
        and not active["dflash"]
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Wrong profile",
    )
    return summarize(data["cases"])


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
