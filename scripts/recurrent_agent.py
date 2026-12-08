"""Measure single-client agent throughput across a continuing tool conversation."""

import argparse
import hashlib
import json
import re
import secrets
import time
import urllib.request
from pathlib import Path

from nanoagent import config
from nanoagent.client import Client, calls, tool_result, tools_for
from nanoagent.connection import Connection

TOOL = tools_for(
    [
        dict(
            name="read_ci_run",
            description="Read the live CI status and verification receipt for a run.",
            parameters={
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
            },
        )
    ]
)


class UserTurnHints(urllib.request.BaseHandler):
    """Add an explicit verification-width option to recurring user turns only."""

    def __init__(self, width):
        self.width = width

    def http_request(self, request):
        data = json.loads(request.data)
        messages = data["messages"]
        if messages[-1]["role"] == "user" and any(
            m["role"] == "tool" for m in messages
        ):
            data["nanoattention_options"] = {"hint_width": self.width}
            request.data = json.dumps(data).encode()
        return request

    https_request = http_request


def measure(url, seed, jobs, effort, hint_width=0):
    """Grade both turns and count all generated tokens over full wall time."""
    client = Client(
        url,
        config.api_key(),
        "recurrent-" + secrets.token_hex(8),
        effort=effort,
        metrics=True,
    )
    if hint_width:
        client.http.add_handler(UserTurnHints(hint_width))
    manual = (
        Path(__file__).resolve().parents[1] / "docs/architecture.md"
    ).read_text()
    history = [
        dict(
            role="system",
            content="You are a release engineer. Use read_ci_run for every live CI check. Report the exact current status and receipt. Project runbook:\n"
            + manual,
        )
    ]
    start = time.monotonic()
    grades = []
    for index in range(jobs):
        ticket = f"CI-{seed:04d}-{index + 1:02d}"
        status = ("passed", "failed", "skipped")[(seed + index) % 3]
        receipt = (
            "EV-"
            + hashlib.sha256(f"studio/{seed}/{index}".encode())
            .hexdigest()[:10]
            .upper()
        )
        history.append(
            dict(
                role="user",
                content=f"Check live CI run {ticket} with read_ci_run. Report the current status and exact verification receipt.",
            )
        )
        valid = False
        try:
            select = client.turn(history, TOOL, 512)
            history.append(select)
            batch = calls(select)
            correct = len(batch) == 1 and batch[0][1:] == (
                "read_ci_run",
                {"run_id": ticket},
            )
            for cid, name, args in batch:
                observation = (
                    {"run_id": ticket, "status": status, "receipt": receipt}
                    if (name, args) == ("read_ci_run", {"run_id": ticket})
                    else {"error": "Unknown tool or run"}
                )
                history.append(
                    tool_result(
                        cid, name, json.dumps(observation, sort_keys=True)
                    )
                )
            if not batch:
                history.append(
                    dict(
                        role="user",
                        content="No tool result was available. Report that verification failed.",
                    )
                )
            answer = client.turn(history, TOOL, 512)
            history.append(answer)
            content = answer.get("content") or ""
            valid = (
                correct
                and not calls(answer)
                and set(
                    re.findall(r"\b(passed|skipped|failed)\b", content.lower())
                )
                == {status}
                and set(re.findall(r"EV-[0-9A-F]{10}", content)) == {receipt}
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            grades.append(
                dict(ticket=ticket, passed=False, detail=str(exc)[:120])
            )
            break
        grades.append(dict(ticket=ticket, passed=valid))
    elapsed = time.monotonic() - start
    output = sum(
        row.get("usage", {}).get("completion_tokens", 0)
        for row in client.requests
    )
    decode = sum(
        row.get("metrics", {}).get("decode_seconds", 0)
        for row in client.requests
    )
    diagnostics = Connection(url, config.api_key())
    phases = {
        "queue_ms": 0,
        "prepare_ms": 0,
        "prefill_seconds": 0,
        "hint_accepted": 0,
        "numerical_retries": 0,
    }
    for row in client.requests:
        if not row.get("id") or not row.get("traced"):
            continue
        trace = diagnostics.request("/nano/traces/" + row["id"])
        for key in phases:
            phases[key] += trace.get(key, trace.get("native", {}).get(key, 0))
    return dict(
        user_hint_width=hint_width,
        phases=phases,
        seed=seed,
        concurrency=1,
        requested_jobs=jobs,
        passed=sum(row["passed"] for row in grades),
        elapsed_s=elapsed,
        decode_s=decode,
        output_tokens=output,
        native_decode_tps=output / decode if decode else None,
        end_to_end_tps=output / elapsed,
        reasoning=effort,
        runbook_sha256=hashlib.sha256(manual.encode()).hexdigest(),
        cases=grades,
    )


def main():
    """Run fresh conversation scopes and publish the weighted result."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--seed", type=int, action="append")
    p.add_argument("--effort", choices=("off", "low"), default="low")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--user-hint-width", type=int, choices=(0, 8, 16, 24, 32), default=0
    )
    args = p.parse_args()
    if not 1 <= args.jobs <= 32:
        p.error("Choose 1–32 jobs per conversation")
    results = []
    for seed in args.seed or [131, 132, 133]:
        result = measure(
            args.url, seed, args.jobs, args.effort, args.user_hint_width
        )
        results.append(result)
        print(
            seed,
            result["passed"],
            "/",
            args.jobs,
            round(result["end_to_end_tps"], 2),
            "end-to-end tok/s",
            flush=True,
        )
        tokens = sum(r["output_tokens"] for r in results)
        decode = sum(r["decode_s"] for r in results)
        report = dict(
            trials=results,
            total_requested=args.jobs * len(results),
            passed=sum(r["passed"] for r in results),
            output_tokens=tokens,
            native_decode_tps=tokens / decode if decode else None,
            end_to_end_tps=tokens / sum(r["elapsed_s"] for r in results),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
