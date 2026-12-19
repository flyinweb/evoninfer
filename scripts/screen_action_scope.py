"""AX-01. Test whether explicit capability boundaries preserve useful actions."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import screen_single_tool as paired
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_compiled_fields import raw_failures
from perf_journal import ROOT, load, read_plan, read_receipt, sha
from screen_serial_actions import serial_request

SCOPE = (
    "The available function is optional. First compare the requested result "
    "to the function's documented output. Check the requested operation, "
    "object, constraints and direction. A related subject is not enough. "
    "Call the function once only if it directly gives that result and you "
    "can supply the required inputs without inventing facts. Use exact "
    "JSON types and omit unspecified options. Otherwise do not call any "
    "function. In one short sentence, explain the mismatch or ask for "
    "the missing information."
)


def scoped_request(payload):
    """Leave explicit caller instructions and multi-tool requests unchanged."""
    serial = serial_request(payload)
    if (
        serial is payload
        or "parallel_tool_calls" in payload
        or len(payload["tools"]) != 1
    ):
        return serial
    system, user = serial["messages"]
    return dict(serial, messages=[dict(system, content=SCOPE), user])


def fixtures():
    """Cross 15 useful and 15 irrelevant requests with both policies."""
    files = []
    for path, digest in paired.SOURCES.items():
        require(sha(paired.bfcl.ROOT / path) == digest, "Changed fixture")
        files.append(paired.bfcl.read_rows(paired.bfcl.ROOT / path))
    questions, answers, negatives = files
    for i in range(15):
        pos, neg = 1 + 26 * i, 1 + 16 * i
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
                parameters=paired.bfcl.schema(
                    fn["parameters"], paired.bfcl.TYPES
                ),
            )
            body = dict(
                model=paired.config.MODEL,
                messages=item["question"][0],
                tools=paired.bfcl.tools_for([tool]),
                user="demo",
                stream=False,
                temperature=0,
                reasoning_effort="off",
                max_tokens=160,
            )
            for n in range(2):
                scoped = bool((i + n + (expected is None)) % 2)
                apply = scoped_request if scoped else serial_request
                yield item["id"], expected, scoped, apply(body)


def compare(rows):
    """Keep positive coverage, raw errors and complete abstentions separate."""
    results = {"serial": {}, "scope": {}}
    negatives = {name: [] for name in results}
    for row, (key, expected, scoped, body) in zip(
        rows, fixtures(), strict=True
    ):
        arm = "scope" if scoped else "serial"
        reason = paired.grade(row, expected)
        require(
            key == row["id"]
            and key not in results[arm]
            and row["scoped"] is scoped
            and row["input_sha256"] == fingerprint(body)
            and reason == row["reason"],
            "Changed first response or input",
        )
        if expected is None:
            negatives[arm].append(row)
        results[arm][key] = reason
    scores = {}
    for arm, verdicts in results.items():
        scores[arm] = dict(
            positive=sum(r == "pass" for r in verdicts.values()),
            negative=sum(r == "abstained" for r in verdicts.values()),
            failures={
                k: r
                for k, r in verdicts.items()
                if r not in ("pass", "abstained")
            },
            **raw_failures(negatives[arm]),
        )
    losses = [
        k
        for k, r in results["serial"].items()
        if r == "pass" and results["scope"][k] != "pass"
    ]
    candidate = scores["scope"]
    return dict(
        scores=scores,
        lost_positive=losses,
        advance=not losses
        and candidate["positive"] >= 14
        and candidate["negative"] == 15
        and not any(
            "error" in row or row.get("finish") == "length"
            for row in rows
            if row["scoped"]
        ),
    )


def audit(path):
    """Verify the guard, reference inputs and complete interleaved order."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    data = load(path / "cases.json")
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-action-scope-v1"
        and plan["command"][-2] == "scripts/screen_action_scope.py"
        and all(
            hashes[key] == sha(ROOT / name)
            for key, name in plan["inputs"].items()
            if name.startswith(("src/", "scripts/"))
        ),
        "Incomplete trial or changed policy",
    )
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["host"]["gpu_cores"] == 38
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["pack_sha256"]
        == hashes["pack"]
        == load(study.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and hashes["ngram"] == hashes["base2"]
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Wrong pack or guard",
    )
    report = compare(data["rows"])
    require(data["report"] == report, "Wrong totals")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        with patch.multiple(paired, fixtures=fixtures, compare=compare):
            paired.run(Path(sys.argv[1]))
