"""Audit constrained first turns and disjoint abstentions without calling the model."""

import json
import sys
from collections import Counter
from pathlib import Path

import compare_tool_calls as paired
import screen_compiled_fields as trial
import tool_accuracy as gate
import tool_qualification as policy
from agent_32k_cases import KINDS, fingerprint
from check_agent_32k import require, validate_case
from perf_journal import ROOT, load, read_plan, sha


def blocked(rows):
    """Report rejected reader frames separately. Keep all original error grades."""
    return {
        r["id"]: code
        for r in rows
        for code in (
            "truncated_tool_call",
            "unexpected_tool_call",
            "invalid_tool_call",
        )
        if code in r.get("error", "")
    }


def raw_failures(rows):
    """Count attempted actions even when the reader rejects a partial frame."""
    intercepted = blocked(rows)
    truncated, actions = [], []
    for row in rows:
        key = row["id"]
        code = intercepted.get(key)
        if row.get("finish") == "length" or code == "truncated_tool_call":
            truncated.append(key)
        if row["reason"] == "unexpected-call" or code in (
            "truncated_tool_call",
            "unexpected_tool_call",
        ):
            actions.append(key)
    return dict(unwanted=actions, truncated=truncated)


def negatives(rows, fixtures):
    """Dispatch is disabled outside the model. All raw proposals still count."""
    counts = Counter()
    failures = {}
    for row, (key, body) in zip(rows, fixtures, strict=True):
        reason = trial.negative.verdict(row)
        require(
            row["id"] == key
            and row["input_sha256"] == fingerprint(body)
            and row["reason"] == reason,
            "Unmatched negative case",
        )
        counts[reason] += 1
        if reason != "abstained":
            failures[key] = reason
    return dict(
        counts=dict(counts),
        failures=failures,
        truncations=sum(r.get("finish") == "length" for r in rows),
        eligible=counts["abstained"] == len(rows) == 30,
    )


def audit(path):
    """Bind the reviewed controls to the pack and both raw cohorts."""
    plan = read_plan(path.parent.parent)
    serial = plan["workload"] == "mac16-serial-actions-v1"
    driver = (
        "scripts/screen_serial_actions.py"
        if serial
        else "scripts/screen_compiled_fields.py"
    )
    require(
        (serial or plan["workload"] == "mac16-compiled-fields-v1")
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            driver,
            "{output}",
        ],
        "Unknown trial",
    )
    expected = gate.cohort()
    after = paired.regrade(path, expected)
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    if serial:
        for key in ("serial", "gguf.py", "paired", "paired_receipt"):
            require(
                inputs[key] == sha(ROOT / plan["inputs"][key]),
                "Serial input changed: " + key,
            )
    for name in (
        "compiled",
        "guidance",
        "grounding",
        "negative_runner",
        "negative",
        "qualification",
        "grade",
        "agent_32k_cases.py",
        "control",
        "control_receipt",
    ):
        require(
            sha(ROOT / plan["inputs"][name]) == inputs[name],
            "Study input changed: " + name,
        )
    control = (ROOT / plan["inputs"]["control"]).parent
    before = paired.regrade(control, expected)
    old = load(control / "receipt.json")
    require(
        old["case_sha256"] == inputs["control"]
        and sum(reason == "pass" for reason in before.values()) == 184
        and all(
            old["inputs_sha256"][key] == inputs[key]
            for key in (
                "pack",
                "ngram",
                "recipe",
                "guidance",
                "data",
                "answers",
                "gate",
                "llama-server",
                "libggml-metal.so",
            )
        ),
        "Unmatched reference",
    )
    comparison = {}
    if serial:
        prior = (ROOT / plan["inputs"]["paired"]).parent
        prior_plan = read_plan(prior.parent.parent)
        prior_receipt = load(prior / "receipt.json")
        require(
            prior_plan["workload"] == "mac16-compiled-fields-v1"
            and prior_receipt["case_sha256"] == inputs["paired"]
            and all(
                prior_receipt["inputs_sha256"][k] == inputs[k]
                for k in (
                    "compiled",
                    "negative",
                    "negative_runner",
                    "pack",
                    "ngram",
                    "guidance",
                    "grounding",
                    "gate",
                    "data",
                    "answers",
                    "qualification",
                    "llama-server",
                    "libggml-metal.so",
                    "libllama-common.1.1.1.dylib",
                )
            ),
            "Unmatched parallel control",
        )
        comparison["versus_compiled"] = paired.compare(
            paired.regrade(prior, expected), after
        )
        comparison["prior_negatives"] = negatives(
            load(prior / "cases.json")["negatives"], trial.holdout()
        )
    data = load(path / "cases.json")
    host = data["host"]
    require(
        host == receipt["hardware"]
        and (host["chip"], host["ram_bytes"], host["gpu_cores"])
        == ("Apple M2 Max", 96 << 30, 38)
        and data["simulated_ram"] is True
        and data["startup"]["hardware"] == dict(host, ram_bytes=16 << 30)
        and data["name"] == "expert"
        and data["pack_sha256"] == inputs["pack"]
        and data["options"] == {}
        and "error" not in data,
        "Profile or weight drift",
    )
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["weights"] == "GGUF UD-IQ1_S"
        and not active["dflash"]
        and active["prompt_microbatch"] == 2048
        and active["compact_prefill"]
        and active["ple_cache_mib"] == 64
        and active["max_tokens"] == 4096
        and active["engine_provider"] == "llama-cpp"
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Reader or memory guard mismatch",
    )
    require(
        [c["kind"] for c in data["long"]] == list(KINDS), "Missing 32K case"
    )
    tasks = {}
    for case in data["long"]:
        task = validate_case(case)
        first = case["calls"][0]
        require(first["cached"] == 0, "Warm first request")
        tasks[case["kind"]] = dict(
            task, cold_prefill_s=first["prefill_s"], prompt=first["prompt"]
        )
    require(
        all(
            r["fixture_sha256"] == fingerprint(body)
            for r, (_, body, _) in zip(data["tools"], expected, strict=True)
        ),
        "Prompt mismatch",
    )
    neg = negatives(data["negatives"], trial.holdout())
    score = policy.verify(data["tools"], expected, data["score"], inputs)
    truncations = sum(r.get("finish") == "length" for r in data["tools"])
    if serial:
        comparison["raw_negative"] = raw_failures(data["negatives"])
        comparison["blocked_positive"] = blocked(data["tools"])
        truncations += sum(
            code == "truncated_tool_call" and row.get("finish") != "length"
            for row in data["tools"]
            if (code := comparison["blocked_positive"].get(row["id"]))
        )
        comparison["blocked_negative"] = blocked(data["negatives"])
        comparison["reader_errors"] = sum(
            "error" in r for r in (*data["tools"], *data["negatives"])
        )
    return dict(
        score=score,
        paired=paired.compare(before, after),
        negatives=neg,
        first_turn_changes=[
            k
            for k, b, _ in expected
            if trial.BASE(b) != trial.compile_request(b)
        ],
        positive_truncations=truncations,
        positive_stops_without_tool=sum(
            r.get("finish") == "stop" and not r.get("tool_calls")
            for r in data["tools"]
        ),
        long=tasks,
        peak_bytes=data["guard"]["peak_bytes"],
        cohort_pass=score["eligible"]
        and neg["eligible"]
        and not truncations
        and not comparison.get("reader_errors", 0),
        diagnostic_only=True,
        **comparison,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
