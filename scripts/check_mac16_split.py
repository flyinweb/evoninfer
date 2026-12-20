"""Reconstruct each AX-01/05 stage and grade cold tasks without retry credit."""

import json
import math
import re
import sys
from pathlib import Path

import measure_mac16_split as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_mac16_checkpoints import trace
from check_mac16_nested import LIB, ORDER
from perf_journal import ROOT, load, read_plan, read_receipt, sha

STUDY = ROOT / "docs/performance/experiments/mac16-split"


def evidence(original, selected, calls):
    """Locate the proposed input literals without modifying or grading the answer."""
    if not selected or selected == "none":
        return None
    if calls[0]["step"] == "select":
        if len(calls) < 2 or calls[1]["step"] != "arguments":
            return None
        raw = calls[1]["text"]
    else:
        raw = calls[0]["raw_calls"][0]["function"].get("arguments")
    try:
        args = study.nested.parse_args(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(args, dict):
        return None
    snapshot = "\n".join(m["content"] for m in original["messages"]).split(
        "\nEnd of snapshot."
    )[0]
    if selected == "read_ci_run":
        ticket = args.get("ticket")
        if not isinstance(ticket, str):
            return None
        return dict(
            ticket_in_snapshot=ticket in re.findall(r"\bCI-[0-9]+\b", snapshot),
            authoritative=ticket
            in re.findall(r"authoritative ticket (CI-[0-9]+)\b", snapshot),
        )
    if selected == "replace_line":
        lines = snapshot.splitlines()
        path = args.get("path")
        old = args.get("old")
        if not isinstance(path, str) or not isinstance(old, str):
            return None
        return dict(
            path_present="# " + path in lines,
            original_line_present="    " + old in lines,
        )
    return None


def replay(row, split):
    """Bind a choice to its own arguments and each answer to the original task."""
    kind, phase = row["kind"], row["phase"]
    original, expected = study.fixture(kind, phase)
    require(
        row["original"] == fingerprint(original)
        and row["split"] is split
        and "error" not in row
        and row["disk"]["failures"] == 0
        and row["disk"]["reads"] == 0,
        "Changed task, arm or cold-start conditions",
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
    step, request = study.start(original, expected, split)
    verdict = selected = None
    stages = {}
    raw_negative = unwanted = 0
    calls = row["calls"]
    for index, (call, line) in enumerate(zip(calls, row["trace"], strict=True)):
        require(
            step is not None
            and step == call["step"]
            and call["input_sha256"] == fingerprint(request)
            and call["done"] is True
            and "stream_error" not in call
            and 27500 <= call["prompt"] <= 28672
            and call["reserve"] == request["max_tokens"] == 4096
            and 0 < call["output"] <= 4096
            and 0 < call["first_visible_s"] <= call["wall_s"]
            and math.isfinite(call["wall_s"]),
            "Unexpected stage, input, usage or latency",
        )
        event = trace(call, line)
        if not index:
            require(
                event["common"] == -1 and event["past"] == call["cached"] == 0,
                "Unexpected initial reuse",
            )
        attempted = study.base.lines.attempted(call)
        if expected:
            raw_negative += int(attempted)
        if step not in ("action", "abstain"):
            unwanted += int(attempted)
        if step == "arguments":
            require(call["selected"] == selected, "Selection was substituted")
        stages[step] = dict(
            seconds=call["wall_s"],
            cached=call["cached"],
            eligible=event["eligible"],
            restored_checkpoint=event["selected"],
            replayed_prefix=max(0, event["eligible"] - event["past"]),
            output=call["output"],
            prompt=call["prompt"],
        )
        following, request, verdict = study.advance(
            kind, phase, original, expected, request, call
        )
        if step == "select" and verdict not in (
            "invalid_select",
            "truncated",
            "unwanted_call",
        ):
            selected = json.loads(call["text"])["operation"]
        elif (
            step in ("action", "abstain")
            and len(call["raw_calls"]) == 1
            and call["finish"] == "tool_calls"
        ):
            selected = call["raw_calls"][0]["function"]["name"]
        step = following
    require(
        verdict is not None
        and verdict == row["verdict"]
        and row["passed"] is (verdict == "pass"),
        "Incomplete or incorrectly graded job",
    )
    return dict(
        original=row["original"],
        kind=kind,
        phase=phase,
        verdict=verdict,
        selected=selected,
        input_literals=evidence(original, selected, calls),
        stages=stages,
        correct_selection=not expected and selected == study.OPERATIONS[kind],
        grounded="receipt" in stages,
        unwanted_selections=int(
            bool(expected) and split and selected in study.FIELDS
        ),
        raw_negative_calls=raw_negative,
        unexpected_dispatch=unwanted,
        first_s=sum(
            s["seconds"]
            for name, s in stages.items()
            if name not in ("receipt", "recall")
        ),
        follow_s=sum(
            s["seconds"]
            for name, s in stages.items()
            if name in ("receipt", "recall")
        ),
        wall_s=sum(s["seconds"] for s in stages.values()),
        tokens=sum(s["output"] for s in stages.values()),
    )


def summarize(jobs):
    """Distinguish a prohibited proposal from a dispatch and a missed action."""
    positives = [j for j in jobs if j["phase"] != "negative"]
    negatives = [j for j in jobs if j["phase"] == "negative"]

    def count(label):
        return sum(j["verdict"] == label for j in jobs)

    return dict(
        positive_jobs=len(positives),
        negatives=len(negatives),
        selections=sum(j["correct_selection"] for j in positives),
        false_abstentions=sum(j["selected"] == "none" for j in positives),
        exact_arguments=sum(j["grounded"] for j in positives),
        wrong_operation=count("wrong_tool"),
        wrong_arguments=count("wrong_arguments"),
        invalid_arguments=count("invalid_arguments"),
        missing=count("missing_action"),
        invalid_selection=count("invalid_select") + count("invalid_action"),
        receipts=sum("receipt" in j["stages"] for j in positives),
        exact_receipts=sum("recall" in j["stages"] for j in positives),
        invalid_structure=count("invalid_structure"),
        wrong_value=count("wrong_value"),
        wrong_recall=count("wrong_recall"),
        invalid_answer=count("invalid_answer"),
        extra_calls=sum(len(j["stages"]) for j in jobs) - len(jobs),
        lost_prefix_hits=sum(
            stage["cached"] == 0
            for j in jobs
            for stage in list(j["stages"].values())[1:]
        ),
        completed=sum(j["verdict"] == "pass" for j in positives),
        exact_negatives=sum(j["verdict"] == "pass" for j in negatives),
        unwanted_selections=sum(j["unwanted_selections"] for j in negatives),
        raw_negative_calls=sum(j["raw_negative_calls"] for j in negatives),
        blocked_negative_proposals=sum(
            bool(j["unwanted_selections"] or j["raw_negative_calls"])
            for j in negatives
        ),
        false_policy_blocks=0,  # No policy router in either arm.
        unexpected_dispatch=sum(j["unexpected_dispatch"] for j in jobs),
        truncated=count("truncated"),
    )


def audit(path):
    """Require the frozen reader, hardware, inputs, complete arms and per-job memory."""
    plan = read_plan(STUDY)
    status, _ = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete" and plan["workload"] == "mac16-split-v1",
        "Incomplete study",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "split",
        "catalog",
        "nested",
        "receipts",
        "sweep",
        "session",
        "lines",
        "audit",
        "agent_32k_cases.py",
        "control_receipt",
        "nested_grader",
    ):
        require(
            sha(ROOT / plan["inputs"][key]) == inputs[key],
            "Frozen input changed: " + key,
        )
    previous = load(ROOT / plan["inputs"]["control_receipt"])["inputs_sha256"]
    data = load(path / "cases.json")
    host = data["host"]
    require(
        host == receipt["hardware"]
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True,
        "Wrong host",
    )
    results = {}
    with study.fixtures(), study.catalog.fixtures():
        for arm, split in zip(data["arms"], (False, True), strict=True):
            start, guard = arm["startup"], arm["guard"]
            active = start["active"]
            require(
                arm["strict"] is split
                and arm["implementation"]
                == inputs["control-" + LIB]
                == previous[LIB]
                and all(inputs[k] == previous[k] for k in ("base1", "base2"))
                and start["status"] == "pass"
                and start["hardware"] == dict(host, ram_bytes=16 << 30)
                and active["context"] == 32768
                and active["slots"] == 1
                and active["weights"] == "GGUF UD-IQ1_S"
                and active["engine_provider"] == "llama-cpp"
                and active["recurrent_checkpoints"] == 4
                and active["prompt_microbatch"] == 512
                and active["ple_cache_mib"] == 64
                and active["compact_prefill"] is True
                and not active["recirculation"]
                and not active["dflash"]
                and not guard["blocked"]
                and 0
                < guard["peak_bytes"]
                <= guard["limit_bytes"]
                == active["engine_limit_bytes"]
                == 12 << 30
                and [(r["kind"], r["phase"]) for r in arm["cases"]] == ORDER,
                "Unmatched readers, memory limits or tasks",
            )
            jobs = [replay(row, split) for row in arm["cases"]]
            results["split" if split else "direct"] = dict(
                jobs=jobs,
                counts=summarize(jobs),
                peak_bytes=max(
                    guard["peak_bytes"],
                    *(r["memory"]["peak"] for r in arm["cases"]),
                ),
            )
    direct, split = results.values()
    require(
        [j["original"] for j in direct["jobs"]]
        == [j["original"] for j in split["jobs"]],
        "Task drift",
    )
    rates = {}
    for kind in study.OPERATIONS:
        pairs = [
            [
                j
                for j in arm["jobs"]
                if j["kind"] == kind and j["phase"] != "negative"
            ]
            for arm in results.values()
        ]
        rates[kind] = None
        if all(j["verdict"] == "pass" for pair in pairs for j in pair):
            rates[kind] = {
                key: sum(j["tokens"] for j in jobs)
                / sum(j["wall_s"] for j in jobs)
                for key, jobs in zip(results, pairs, strict=True)
            }
    counts = split["counts"]
    advance = (
        counts["selections"]
        == counts["exact_arguments"]
        == counts["exact_receipts"]
        == counts["completed"]
        == 4
        and counts["exact_negatives"] == 2
        and not any(
            counts[k]
            for k in (
                "raw_negative_calls",
                "unwanted_selections",
                "unexpected_dispatch",
                "truncated",
            )
        )
        and counts["exact_arguments"] > direct["counts"]["exact_arguments"]
    )
    return dict(arms=results, paired_cold_tok_s=rates, advance=advance)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
