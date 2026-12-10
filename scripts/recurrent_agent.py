"""Measure single-client agent throughput across a continuing tool conversation."""

import argparse
import hashlib
import json
import re
import secrets
import time
import urllib.request
from pathlib import Path

from evoninfer import config
from evoninfer.client import Client, calls, tool_result, tools_for
from evoninfer.connection import Connection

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


def message_bytes(message, call_ids):
    """Encode a message for comparisons, numbering transport call IDs in order."""
    data = dict(message)
    if "tool_calls" in data:
        calls = []
        for original in data["tool_calls"] or ():
            call = dict(original)
            if "id" in call:
                call["id"] = call_ids.setdefault(call["id"], len(call_ids))
            calls.append(call)
        data["tool_calls"] = calls
    if "tool_call_id" in data:
        key = data["tool_call_id"]
        data["tool_call_id"] = call_ids.setdefault(key, len(call_ids))
    return json.dumps(
        data, separators=(",", ":"), sort_keys=True, ensure_ascii=False
    ).encode()


def attach_turns(history, records):
    """Fingerprint completed and interrupted turns after the timed conversation."""
    prefix = hashlib.sha256()
    hashes = [prefix.hexdigest()]
    call_ids = {}
    for message in history:
        raw = message_bytes(message, call_ids)
        prefix.update(len(raw).to_bytes(8, "big"))
        prefix.update(raw)
        hashes.append(prefix.hexdigest())
    for grade, phase, length, reply, request in records:
        usage = request.get("usage", {})
        grade.setdefault("turns", []).append(
            dict(
                phase=phase,
                history_sha256=hashes[length],
                response_sha256=hashlib.sha256(
                    message_bytes(reply, {})
                ).hexdigest()
                if reply is not None
                else None,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens", 0),
                reasoning_tokens=usage.get("completion_tokens_details", {}).get(
                    "reasoning_tokens"
                ),
                native=request.get("metrics", {}),
            )
        )


class VerificationPolicy(urllib.request.BaseHandler):
    """Apply explicit verification caps only to their configured turn types."""

    def __init__(self, width, warmup, first_tool_cap):
        self.width = width
        self.first_tool_cap = first_tool_cap
        self.warmup = warmup

    def http_request(self, request):
        data = json.loads(request.data)
        messages = data["messages"]
        completed = sum(m["role"] == "tool" for m in messages)
        role = messages[-1]["role"]
        options = {}
        if self.width and role == "user" and completed >= self.warmup:
            options["hint_width"] = self.width
        elif self.first_tool_cap and role == "tool" and completed == 1:
            options["verify_cap"] = self.first_tool_cap
        if options:
            data.setdefault("nanoattention_options", {}).update(options)
            request.data = json.dumps(data).encode()
        return request

    https_request = http_request


def opening_history(manual, compact):
    """Build the original system message shared by the grader and fixed-input probes."""
    instruction = "You are a release engineer. Use read_ci_run for every live CI check. Report the exact current status and receipt."
    if compact:
        instruction += " Report the observed values in two lines, labelled Status and Receipt. Omit explanations and alternatives."
    return [
        dict(
            role="system", content=instruction + " Project runbook:\n" + manual
        )
    ]


def ticket_message(ticket):
    """Format a live ticket exactly as the recurrent evaluator submits it."""
    return dict(
        role="user",
        content=f"Check live CI run {ticket} with read_ci_run. Report the current status and exact verification receipt.",
    )


def measure(
    url,
    seed,
    jobs,
    effort,
    hint_width=0,
    warmup=1,
    capture=False,
    compact=False,
    first_tool_cap=0,
    shared_scope=None,
    moe_mode=None,
    *,
    api_key=None,
):
    """Grade both turns and count all generated tokens over full wall time."""
    key = api_key if api_key is not None else config.api_key()
    client = Client(
        url,
        key,
        shared_scope or ("recurrent-" + secrets.token_hex(8)),
        effort=effort,
        metrics=True,
        moe_mode=moe_mode,
    )
    if hint_width or first_tool_cap:
        client.http.add_handler(
            VerificationPolicy(hint_width, warmup, first_tool_cap)
        )
    manual = (
        Path(__file__).resolve().parent / "fixtures/recurrent-runbook.txt"
    ).read_text()
    history = opening_history(manual, compact)
    records = []

    def turn(grade, phase):
        if not capture:
            return client.turn(history, TOOL, 512)
        offset = len(client.requests)
        length = len(history)
        reply = None
        try:
            reply = client.turn(history, TOOL, 512)
            return reply
        finally:
            request = (
                client.requests[offset] if len(client.requests) > offset else {}
            )
            records.append((grade, phase, length, reply, request))

    start = time.monotonic()
    grades = []
    for index in range(jobs):
        begin = time.monotonic()
        issued = len(client.requests)
        ticket = f"CI-{seed:04d}-{index + 1:02d}"
        status = ("passed", "failed", "skipped")[(seed + index) % 3]
        receipt = (
            "EV-"
            + hashlib.sha256(f"studio/{seed}/{index}".encode())
            .hexdigest()[:10]
            .upper()
        )
        history.append(ticket_message(ticket))
        grade = dict(ticket=ticket, passed=False)
        phase = "tool_selection"
        batch = None
        content = None
        try:
            select = turn(grade, phase)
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
            phase = "final_answer"
            answer = turn(grade, phase)
            history.append(answer)
            content = answer.get("content") or ""
            checks = dict(
                tool_and_arguments=correct,
                final_answer=not calls(answer),
                status_words=set(
                    re.findall(r"\b(passed|skipped|failed)\b", content.lower())
                )
                == {status},
                receipt=set(re.findall(r"EV-[0-9A-F]{10}", content))
                == {receipt},
            )
            grade.update(checks=checks, passed=all(checks.values()))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            grade.update(detail=str(exc)[:120], failed_phase=phase)
        grade["elapsed_s"] = time.monotonic() - begin
        tokens = [
            r.get("usage", {}).get("completion_tokens", 0)
            for r in client.requests[issued:]
        ]
        grade["output_tokens"] = sum(tokens)
        if capture and not grade["passed"]:
            grade.update(
                expected_status=status,
                expected_receipt=receipt,
                turn_tokens=tokens,
            )
            if batch is not None:
                grade["selected_calls"] = [
                    {"name": name, "arguments": args} for _, name, args in batch
                ]
                grade["selection_receipts"] = re.findall(
                    r"EV-[0-9A-F]{10}", select.get("content") or ""
                )
            if content is not None:
                grade["observed_answer"] = content[:500]
        grades.append(grade)
        if "detail" in grade:
            break
    elapsed = time.monotonic() - start
    if capture:
        attach_turns(history, records)
    output = sum(
        row.get("usage", {}).get("completion_tokens", 0)
        for row in client.requests
    )
    decode = sum(
        row.get("metrics", {}).get("decode_seconds", 0)
        for row in client.requests
    )
    diagnostics = Connection(url, key)
    phases = {
        "queue_ms": 0,
        "prepare_ms": 0,
        "prefill_seconds": 0,
        "new_prefill_tokens": 0,
        "static_prefix_reused": 0,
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
        completed_turns_before_hint=warmup,
        first_tool_verify_cap=first_tool_cap,
        same_tenant_across_seeds=shared_scope is not None,
        response_contract="two-labels" if compact else "original",
        moe_mode=moe_mode,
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
    p.add_argument(
        "--moe-mode",
        choices=(0, 1, 2),
        type=int,
        help="Select the native expert verification path for every turn. Omit to use the service default.",
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--user-hint-width", type=int, choices=(0, 8, 16, 24, 32), default=0
    )
    p.add_argument("--hint-warmup", type=int, choices=range(1, 17), default=1)
    p.add_argument(
        "--capture-failures",
        action="store_true",
        help="Save synthetic per-turn history and response fingerprints, token and native phase counters, plus failing tool calls and receipts.",
    )
    p.add_argument(
        "--compact-report",
        action="store_true",
        help="Test an explicit two-field reporting instruction with the same status and receipt oracle.",
    )
    p.add_argument(
        "--first-tool-cap",
        choices=(0, 1, 2, 4, 8),
        type=int,
        default=0,
        help="Override DFlash verification width on the first tool observation only.",
    )
    p.add_argument(
        "--shared-prefix-scope",
        action="store_true",
        help="Use one fresh tenant for all separate conversations, allowing same-tenant runbook reuse.",
    )
    p.add_argument(
        "--startup-jobs",
        type=int,
        default=0,
        help="Additionally report complete jobs after this many initial jobs per conversation. The main result always includes every job.",
    )
    args = p.parse_args()
    if not 0 <= args.startup_jobs < args.jobs:
        p.error(
            "The requested startup window must fit inside each conversation"
        )
    if not 1 <= args.jobs <= 32:
        p.error("Choose 1–32 jobs per conversation")
    results = []
    scope = (
        ("recurrent-tenant-" + secrets.token_hex(12))
        if args.shared_prefix_scope
        else None
    )
    for seed in args.seed or [131, 132, 133]:
        result = measure(
            args.url,
            seed,
            args.jobs,
            args.effort,
            args.user_hint_width,
            args.hint_warmup,
            args.capture_failures,
            args.compact_report,
            args.first_tool_cap,
            scope,
            moe_mode=args.moe_mode,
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
        if args.startup_jobs:
            later = [
                case
                for trial in results
                for case in trial["cases"][args.startup_jobs :]
            ]
            elapsed = sum(case["elapsed_s"] for case in later)
            output = sum(case["output_tokens"] for case in later)
            report["after_startup"] = dict(
                startup_jobs_per_conversation=args.startup_jobs,
                requested=(args.jobs - args.startup_jobs) * len(results),
                passed=sum(case["passed"] for case in later),
                elapsed_s=elapsed,
                output_tokens=output,
                end_to_end_tps=output / elapsed if elapsed else None,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
