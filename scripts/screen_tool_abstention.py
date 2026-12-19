"""Compare tool abstention on a fixed, disjoint BFCL irrelevance sample."""

import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac_tools as bfcl
import screen_mac16
import screen_mixed_tools as mixed
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha
from screen_quantized_peers import detail
from screen_tool_policy import guide

from evoninfer import config, hardware, memory

FILE = "BFCL_v4_irrelevance.json"
DIGEST = "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6"
MARKUP = re.compile(r"<\s*(?:tool_call\b|function\s*=|\|tool_call\b)", re.I)
ARM = "expert"
WORKLOAD = "mac16-tool-abstention-v1"


def requests():
    """Select the same stride as the positive diagnostic and alternate order."""
    path = bfcl.ROOT / FILE
    require(sha(path) == DIGEST, "Unexpected negative fixture")
    items = bfcl.read_rows(path)
    require(len(items) == 240, "Changed irrelevance cohort")
    for index, item in enumerate(items[::8]):
        key = item["id"]
        require(key == f"irrelevance_{index * 8}", "Unexpected BFCL ID")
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
        guided = guide(body)
        require(guided is not body, "Missing intervention")
        for j in range(2):
            enabled = bool((index + j) % 2)
            yield key, enabled, guided if enabled else body


def verdict(row):
    """Reject unexpected calls, malformed replies, markup and truncation."""
    if "error" in row:
        return "request-error"
    message = row["message"]
    if (
        message.get("tool_calls")
        or message.get("function_call") is not None
        or row["finish"] in ("tool_calls", "function_call")
    ):
        return "unexpected-call"
    text = message.get("content")
    if (
        not isinstance(text, str)
        or not text.strip()
        or message.get("role") != "assistant"
        or message.get("tool_calls") not in (None, [])
    ):
        return "invalid-response"
    if MARKUP.search(text):
        return "tool-markup"
    if row["finish"] != "stop":
        return "incomplete"
    return "abstained"


def compare(rows, fixtures):
    """Keep abstention and unexpected calls separate from answer accuracy."""
    report = {
        arm: dict(abstained=0, failures={}, attempted=0)
        for arm in ("original", "guided")
    }
    for row, (key, enabled, body) in zip(rows, fixtures, strict=True):
        reason = verdict(row)
        require(
            row["id"] == key
            and row["guided"] is enabled
            and row["input_sha256"] == fingerprint(body)
            and row["reason"] == reason,
            "Changed abstention input or verdict",
        )
        result = report["guided" if enabled else "original"]
        result["attempted"] += 1
        if reason == "abstained":
            result["abstained"] += 1
        else:
            result["failures"][key] = reason
    return report


def audit(path):
    """Bind the regrade to the actual private pack, fixture and journal."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(
        status == "complete" and digest and plan["workload"] == WORKLOAD,
        "Incomplete negative trial",
    )
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "negative_runner",
        "guidance",
        "grader",
        "schema",
        "tool_parser",
    ):
        require(
            sha(ROOT / plan["inputs"][key]) == inputs[key],
            "Changed audit input",
        )
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["simulated_ram"] is True
        and data["name"] == ARM
        and data["pack_sha256"]
        == inputs["pack"]
        == load(study.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and inputs["ngram"] == inputs["base2"]
        and inputs["negative"] == DIGEST
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and active["weights"] == "GGUF UD-IQ1_S"
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == screen_mac16.LIMIT,
        "Wrong pack or configuration",
    )
    report = compare(data["rows"], requests())
    require(data["report"] == report, "Changed negative totals")
    return report


def run(output):
    """Use the exact same isolated worker and never execute a generated call."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["gpu_cores"] == 38
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1,
        "Host or output",
    )
    pack = ROOT / ".build/mixed" / ARM / "evon-00001-of-00002.gguf"
    rows = []
    data = dict(
        host=host,
        name=ARM,
        pack_sha256=sha(pack),
        simulated_ram=True,
        rows=rows,
    )
    fixtures = list(requests())
    try:
        with (
            patch.dict(os.environ, SCREEN_MAC16="iq1-compact", WEIGHT_ARM=ARM),
            screen_mac16.server(
                __file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            for key, enabled, body in fixtures:
                row = dict(
                    id=key, guided=enabled, input_sha256=fingerprint(body)
                )
                rows.append(row)
                save(output, data)
                try:
                    response = client.post("/v1/chat/completions", json=body)
                    choice = response.raise_for_status().json()["choices"][0]
                    row.update(
                        finish=choice["finish_reason"],
                        message=choice["message"],
                    )
                except Exception as exc:
                    row["error"] = detail(exc)
                row["reason"] = verdict(row)
                save(output, data)
                print(key, enabled, row["reason"], flush=True)
                guard = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == screen_mac16.LIMIT
                    and memory.pressure() == 1,
                    "Memory guard",
                )
                require(
                    len(rows) < 3 or not all("error" in r for r in rows[-3:]),
                    "Transport errors",
                )
            data["report"] = compare(rows, fixtures)
    finally:
        save(output, data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(mixed.worker())
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
