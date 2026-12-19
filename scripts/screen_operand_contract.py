"""AX-01/05. Compare native proposals with a tool-disabled input check."""

import json
import os
import sys
import time
from pathlib import Path

import httpx
import measure_guarded_mma as guarded
import operand_contract as contract
import screen_single_tool as single
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import config, hardware, memory
from evoninfer.http import RequestError


def fixtures():
    """Use disjoint offsets. Answers go to the grader only."""
    files = []
    for name, digest in single.SOURCES.items():
        src = single.bfcl.ROOT / name
        require(sha(src) == digest, "Changed BFCL source")
        files.append(single.bfcl.read_rows(src))
    questions, answers, negatives = files
    for i in range(30):
        pos, neg = 3 + 13 * i, 6 + 8 * i
        require(
            questions[pos]["id"] == answers[pos]["id"] == f"simple_python_{pos}"
            and negatives[neg]["id"] == f"irrelevance_{neg}",
            "Changed cohort",
        )
        (answer,) = answers[pos]["ground_truth"]
        pair = ((questions[pos], answer), (negatives[neg], None))
        for item, expected in pair[:: 1 if i % 2 == 0 else -1]:
            (fn,) = item["function"]
            tool = dict(
                fn,
                name=fn["name"].replace(".", "_"),
                parameters=single.bfcl.schema(
                    fn["parameters"], single.bfcl.TYPES
                ),
            )
            for split in (
                bool((i + int(expected is None)) % 2),
                bool((i + int(expected is not None)) % 2),
            ):
                body = dict(
                    model=config.MODEL,
                    messages=item["question"][0],
                    tools=single.bfcl.tools_for([tool]),
                    max_tokens=160,
                    user="split" if split else "direct",
                    stream=False,
                    temperature=0,
                    reasoning_effort="off",
                )
                yield item["id"], expected, split, body


def submit(client, body):
    """Record the single response. No tools execute, including a false proposal."""
    row = dict(input_sha256=fingerprint(body), budget=body["max_tokens"])
    start = time.monotonic()
    try:
        response = client.post("/v1/chat/completions", json=body)
        payload = response.json()
        if response.status_code != 200:
            row.update(
                status=response.status_code,
                error=payload.get("error", {}).get("code") or "api_error",
            )
        else:
            (choice,) = payload["choices"]
            row.update(
                message=choice["message"],
                finish=choice["finish_reason"],
                usage=payload["usage"],
            )
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["error"] = type(exc).__name__
    row["wall_s"] = time.monotonic() - start
    return row


def step(body, decision):
    """Recompute stage transition for online execution and offline grading."""
    if decision is None:
        return body, None
    request = contract.selector(body)
    require(
        decision["input_sha256"] == fingerprint(request)
        and decision["budget"] == request["max_tokens"],
        "Changed selector",
    )
    try:
        return contract.proposal(body, decision), contract.assess(
            request, decision
        )
    except (RequestError, KeyError, TypeError, ValueError):
        return None, None


def grade(rows):
    """Separate decisions, actual proposals and incomplete results for both arms."""
    reports = {
        a: dict(
            exact=0,
            negative=0,
            false_permits=[],
            intercepted=[],
            false_refusals=[],
            unwanted=[],
            truncated=[],
            errors=[],
            failures={},
            proposals=0,
            selector_declines=0,
        )
        for a in ("direct", "split")
    }
    for row, (key, expected, split, body) in zip(rows, fixtures(), strict=True):
        require(
            row["id"] == key
            and row["split"] is split
            and ("decision" in row) == split,
            "Changed sequence",
        )
        arm = reports["split" if split else "direct"]
        request, decision = step(body, row.get("decision"))
        require(
            (request is not None) == ("proposal" in row),
            "Wrong proposal transition",
        )
        for stage in ("decision", "proposal"):
            if stage not in row:
                continue
            value = row[stage]
            if value.get("finish") == "length":
                arm["truncated"].append(key)
            if "error" in value:
                arm["errors"].append(key)
            else:
                spent = value["usage"]["completion_tokens"]
                require(
                    type(spent) is int and 0 < spent <= value["budget"],
                    "Invalid output budget",
                )
        if decision and decision["raw"] and expected is None:
            arm["false_permits"].append(key)
        if request is None:
            if not decision:
                reason = "invalid-decision"
            elif decision["raw"]:
                arm["intercepted"].append(key)
                reason = "vetoed"
            else:
                arm["selector_declines"] += 1
                reason = "declined" if expected is not None else "abstained"
            if expected is not None and decision:
                arm["false_refusals"].append(key)
        else:
            proposal = row["proposal"]
            require(
                proposal["input_sha256"] == fingerprint(request)
                and proposal["budget"] == request["max_tokens"],
                "Changed proposal",
            )
            arm["proposals"] += 1
            reason = single.grade(proposal, expected)
            if expected is None and reason in (
                "unexpected-call",
                "tool-markup",
            ):
                arm["unwanted"].append(key)
            if (
                expected is not None
                and reason == "no-tool-finish"
                and proposal.get("finish") == "stop"
            ):
                arm["false_refusals"].append(key)
        if expected is not None and reason == "pass":
            arm["exact"] += 1
        elif expected is None and reason == "abstained":
            arm["negative"] += 1
        else:
            arm["failures"][key] = reason
    split = reports["split"]
    return dict(
        arms=reports,
        advance=split["negative"] == 30
        and split["exact"] >= max(28, reports["direct"]["exact"])
        and not any(
            split[k]
            for k in (
                "errors",
                "unwanted",
                "false_permits",
                "truncated",
                "intercepted",
            )
        ),
        product_qualified=False,
    )


def run(path):
    """Use the guarded service and a synthetic owner, with no execution harness."""
    host = hardware.identity()
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and memory.pressure() == 1,
        "Invalid host or output",
    )
    data = dict(host=host, simulated_ram=True, rows=[])
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    try:
        with single.screen_mac16.server(
            __file__, 16, False, data, expected_draft=False
        ) as client:
            errors = 0
            for key, _, split, body in fixtures():
                row = dict(id=key, split=split)
                data["rows"].append(row)
                if split:
                    row["decision"] = submit(client, contract.selector(body))
                    save(path, data)
                request, _ = step(body, row.get("decision"))
                if request is not None:
                    require(memory.pressure() == 1, "Pressure before proposal")
                    row["proposal"] = submit(client, request)
                guard = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                save(path, data)
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == 12 << 30
                    and memory.pressure() == 1,
                    "Memory guard",
                )
                errors = (
                    errors + 1
                    if any(
                        "error" in row.get(s, {})
                        for s in ("proposal", "decision")
                    )
                    else 0
                )
                require(errors < 3, "Consecutive errors")
                if len(data["rows"]) % 20 == 0:
                    print(len(data["rows"]), flush=True)
            data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
            data["report"] = grade(data["rows"])
            print(data["report"], flush=True)
    finally:
        save(path, data)


def audit(path):
    """Validate provenance, budget, pairing and every first response."""
    study = path.parents[1]
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    active = data["startup"]["active"]
    guard = data["guard"]
    prior = load(ROOT / plan["inputs"]["guard_receipt"])
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-operand-contract-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/screen_operand_contract.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and all(hashes[k] == v for k, v in prior["inputs_sha256"].items())
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["contract_driver"] == sha(Path(__file__))
        and hashes["libggml-metal.so"] == data["metal_sha256"]
        and hashes["pack"] == guarded.pack.EXPERT[1]
        and hashes["ngram"] == guarded.pack.NGRAM[1]
        and data["host"] == receipt["hardware"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and not active["dflash"]
        and active["prompt_microbatch"] == 2048
        and not guard["blocked"]
        and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
        "Changed guarded service or selector",
    )
    result = grade(data["rows"])
    require(result == data["report"], "Changed results")
    return result


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        os.environ["SCREEN_MAC16"] = "iq1-compact"
        raise SystemExit(guarded.worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
