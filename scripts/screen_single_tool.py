"""Disjoint positive and negative probes of optional single-function use."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac_tools as bfcl
import screen_mac16
import screen_mixed_tools as mixed
import screen_tool_abstention as negative
import tool_accuracy
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha
from screen_quantized_peers import detail
from screen_tool_policy import guide

from evoninfer import config, hardware, memory

SIMPLE = "BFCL_v4_simple_python.json"
SOURCES = {
    SIMPLE: "82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    "possible_answer/"
    + SIMPLE: "90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
    negative.FILE: negative.DIGEST,
}
SCOPE = (
    "Only one tool is available. It is optional. Compare what it returns "
    "with the result the user asked for. A shared topic is insufficient. "
    "If it solves a different problem, answer directly without using it. "
    "Never make up inputs just to use a tool. If the tool directly solves "
    "the request and the necessary inputs are available, call it once."
)


def candidate(payload):
    """Apply only to an initial automatic request with a single function."""
    guided = guide(payload)
    if (
        guided is payload
        or len(payload["tools"]) != 1
        or payload.get("response_format")
    ):
        return payload
    guided["messages"][0]["content"] = SCOPE
    return guided


def fixtures():
    """Alternate arm order within both classes. No overlap with stride-eight negatives."""
    files = []
    for path, digest in SOURCES.items():
        require(sha(bfcl.ROOT / path) == digest, "Changed fixture")
        files.append(bfcl.read_rows(bfcl.ROOT / path))
    questions, answers, negatives = files
    for i in range(15):
        pos, neg = 4 + 26 * i, 4 + 16 * i
        require(
            questions[pos]["id"] == answers[pos]["id"] == f"simple_python_{pos}"
            and negatives[neg]["id"] == f"irrelevance_{neg}",
            "Unexpected case",
        )
        (truth,) = answers[pos]["ground_truth"]
        for item, expected in ((questions[pos], truth), (negatives[neg], None)):
            (fn,) = item["function"]
            tool = dict(
                fn,
                name=fn["name"].replace(".", "_"),
                parameters=bfcl.schema(fn["parameters"], bfcl.TYPES),
            )
            body = dict(
                model=config.MODEL,
                messages=item["question"][0],
                tools=bfcl.tools_for([tool]),
                user="demo",
                stream=False,
                temperature=0,
                reasoning_effort="off",
                max_tokens=160,
            )
            for n in range(2):
                scoped = bool((i + n + (expected is None)) % 2)
                yield (
                    item["id"],
                    expected,
                    scoped,
                    candidate(body) if scoped else guide(body),
                )


def grade(row, expected):
    """Grade the only observed response with the appropriate frozen rubric."""
    if expected is None:
        return negative.verdict(row)
    return tool_accuracy.verdict(
        dict(row, tool_calls=row.get("message", {}).get("tool_calls")), expected
    )


def compare(rows):
    """Validate order, condition, prompt and verdict before counting."""
    report = {
        name: {
            kind: dict(correct=0, failures={})
            for kind in ("positive", "negative")
        }
        for name in ("guidance", "scope")
    }
    for row, (key, expected, scoped, body) in zip(
        rows, fixtures(), strict=True
    ):
        reason = grade(row, expected)
        require(
            key == row["id"]
            and row["scoped"] is scoped
            and row["input_sha256"] == fingerprint(body)
            and reason == row["reason"],
            "Changed first response or input",
        )
        result = report["scope" if scoped else "guidance"][
            "positive" if expected else "negative"
        ]
        if reason == ("pass" if expected else "abstained"):
            result["correct"] += 1
        else:
            result["failures"][key] = reason
    return report


def audit(path):
    """Require a completed guarded run and the exact grading inputs."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-single-tool-v1",
        "Incomplete trial",
    )
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "selection",
        "negative_runner",
        "guidance",
        "gate",
        "grader",
        "schema",
    ):
        require(
            inputs[key] == sha(ROOT / plan["inputs"][key]),
            "Changed policy or grader",
        )
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["simulated_ram"] is True
        and data["pack_sha256"]
        == inputs["pack"]
        == load(study.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and inputs["base2"] == inputs["ngram"]
        and data["startup"]["status"] == "pass"
        and active["slots"] == 1
        and active["context"] == 32768
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == screen_mac16.LIMIT,
        "Wrong pack or guard",
    )
    report = compare(data["rows"])
    require(report == data["report"], "Incorrect totals")
    return report


def run(output):
    """Record all pairs without retries, grading repairs or dispatch."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1,
        "Host or output",
    )
    rows = []
    data = dict(
        host=host,
        simulated_ram=True,
        rows=rows,
        pack_sha256=sha(ROOT / ".build/mixed/expert/evon-00001-of-00002.gguf"),
    )
    try:
        with (
            patch.dict(
                os.environ, SCREEN_MAC16="iq1-compact", WEIGHT_ARM="expert"
            ),
            screen_mac16.server(
                mixed.__file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            for key, expected, scoped, body in fixtures():
                row = dict(
                    id=key, scoped=scoped, input_sha256=fingerprint(body)
                )
                rows.append(row)
                save(output, data)
                try:
                    result = client.post(
                        "/v1/chat/completions", json=body
                    ).raise_for_status()
                    choice = result.json()["choices"][0]
                    row.update(
                        finish=choice["finish_reason"],
                        message=choice["message"],
                    )
                except Exception as exc:
                    row["error"] = detail(exc)
                row["reason"] = grade(row, expected)
                print(key, scoped, row["reason"], flush=True)
                guard = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                save(output, data)
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == screen_mac16.LIMIT
                    and memory.pressure() == 1,
                    "Guard failed",
                )
                require(
                    len(rows) < 3 or not all("error" in r for r in rows[-3:]),
                    "Transport errors",
                )
            data["report"] = compare(rows)
    finally:
        save(output, data)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
