"""Measure correct agent jobs per minute and verified prefix reuse."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import secrets
import time
from pathlib import Path

from evoninfer.client import Client, calls, tool_result, tools_for
from evoninfer.config import api_key, configured_api_url, explicit_api_key
from evoninfer.store import Store


def common_checkpoint(left, right, block):
    """Count matching complete blocks while reserving the final logits row."""
    if block <= 0:
        raise ValueError("Block size must be positive")
    limit = max(0, min(len(left), len(right)) - 1)
    common = next((i for i in range(limit) if left[i] != right[i]), limit)
    return common // block * block


def ticket_case(seed, index, lines):
    """Build the versioned work order, observation and input fingerprint."""
    rng = random.Random(seed * 100000 + index)
    ticket = f"Q-{rng.randrange(1000000):06d}"
    receipt = f"{rng.getrandbits(40):010x}"
    status = rng.choice(["passed", "failed", "skipped"])
    tool = tools_for(
        [
            dict(
                name="read_ci_run",
                description="Read the status and receipt of a CI run.",
                parameters={
                    "type": "object",
                    "properties": {"ticket": {"type": "string"}},
                    "required": ["ticket"],
                },
            )
        ]
    )
    system = "You inspect CI runs with the read_ci_run tool. Return the status and receipt from the tool as one JSON object."
    if lines:
        system += "\nReference directory for this release:\n" + "\n".join(
            f"Package {i:04}: release candidate, integration test assigned to team {i % 7}."
            for i in range(lines)
        )
    messages = [
        dict(role="system", content=system),
        dict(
            role="user",
            content=f"Read CI run {ticket}. Reply only with JSON containing status and receipt.",
        ),
    ]
    fingerprint = hashlib.sha256(
        json.dumps([messages, tool, status, receipt], sort_keys=True).encode()
    ).hexdigest()
    return messages, tool, ticket, status, receipt, fingerprint


def _job(
    url,
    key,
    seed,
    index,
    lines,
    scope,
    moe_mode,
    external_model=None,
    reference_effort=None,
):
    messages, tool, ticket, status, receipt, fingerprint = ticket_case(
        seed, index, lines
    )
    client = Client(
        url,
        key,
        scope,
        effort="off" if external_model is None else reference_effort,
        metrics=external_model is None,
        moe_mode=moe_mode,
        external_model=external_model,
    )
    start = time.monotonic()
    try:
        msg = client.turn(messages, tool, 256)
        observed = calls(msg)
        if len(observed) != 1 or observed[0][1:] != (
            "read_ci_run",
            {"ticket": ticket},
        ):
            raise ValueError("Tool selection or ticket mismatch")
        expected = {"status": status, "receipt": receipt}
        messages.extend(
            [
                msg,
                tool_result(
                    observed[0][0], "read_ci_run", json.dumps(expected)
                ),
            ]
        )
        answer = client.turn(messages, tool, 256)
        if answer.get("tool_calls"):
            raise ValueError("Unexpected tool call after the observation")
        final_text = (answer.get("content") or "").strip()
        if not final_text:
            raise ValueError("Empty final message")
        try:
            observed_value = json.loads(final_text)
        except json.JSONDecodeError as exc:
            raise ValueError("Final message was not a JSON document") from exc
        if observed_value != expected:
            raise ValueError("Receipt or status mismatch")
        passed, reason = True, None
    except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
        passed, reason = False, type(error).__name__ + ": " + str(error)[:120]
    return dict(
        index=index,
        input_sha256=fingerprint,
        passed=passed,
        failure=reason,
        wall_s=time.monotonic() - start,
        requests=client.requests,
    )


def measure(
    url,
    key,
    seed,
    jobs,
    clients,
    lines,
    *,
    moe_mode=None,
    external_model=None,
    reference_effort=None,
):
    """Evaluate identical seeded transactions under a bounded concurrency level."""
    scope = f"bench-{seed}"
    if moe_mode is not None:
        # Isolate matched arms while keeping reuse between clients in each arm.
        scope += "-" + secrets.token_hex(8)
    tick = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        records = list(
            pool.map(
                lambda i: _job(
                    url,
                    key,
                    seed,
                    i,
                    lines,
                    scope,
                    moe_mode,
                    external_model,
                    reference_effort,
                ),
                range(jobs),
            )
        )
    elapsed = time.monotonic() - tick
    requests = [r for job in records for r in job["requests"] if "usage" in r]
    counts = [r["usage"].get("completion_tokens") for r in requests]
    output = (
        sum(counts) if all(type(n) is int and n >= 0 for n in counts) else None
    )
    if external_model is not None and not counts:
        output = None
    decode = sum(
        r.get("metrics", {}).get("decode_seconds", 0) for r in requests
    )
    passed = sum(row["passed"] for row in records)
    return dict(
        **({"moe_mode": moe_mode} if moe_mode is not None else {}),
        **(
            {
                "request_profile": "qualification"
                if reference_effort
                else "portable-chat",
                "model": external_model,
                "wire_reasoning_effort": reference_effort,
            }
            if external_model is not None
            else {}
        ),
        seed=seed,
        jobs=jobs,
        clients=clients,
        reference_lines=lines,
        passed=passed,
        wall_s=elapsed,
        correct_per_minute=60 * passed / elapsed,
        output_tokens=output,
        end_to_end_tps=output / elapsed if output is not None else None,
        decode_tps=output / decode
        if output is not None
        and decode
        and all("decode_seconds" in r.get("metrics", {}) for r in requests)
        else None,
        p95_job_s=sorted(r["wall_s"] for r in records)[
            math.ceil(0.95 * jobs) - 1
        ],
        cases=records,
    )


def main(argv=None):
    """Write one comparable, credential-free JSON measurement."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url")
    p.add_argument(
        "--openai-model",
        help="Model ID on another Chat Completions endpoint. Requires --url. "
        "Set EVON_BENCH_API_KEY only if that server requires a key.",
    )
    p.add_argument(
        "--match-reference",
        nargs="?",
        const="off",
        choices=("off", "none"),
        help="With --openai-model, send the published user scope, completion cap and explicit reasoning-off setting.",
    )
    p.add_argument("--seed", type=int, default=1208)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--clients", type=int, default=4)
    p.add_argument(
        "--moe-mode",
        choices=(0, 1, 2),
        type=int,
        help="Benchmark a native expert verification path in a fresh tenant shared by this run's clients.",
    )
    p.add_argument("--reference-lines", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if not (
        1 <= args.jobs <= 512
        and 1 <= args.clients <= 16
        and 0 <= args.reference_lines <= 1000
    ):
        p.error("Use 1–512 jobs, 1–16 clients and 0–1000 reference lines")
    if args.match_reference and args.openai_model is None:
        p.error("--match-reference requires --openai-model")
    if args.openai_model is not None:
        if not args.openai_model.strip() or not args.url:
            p.error("--openai-model needs a model ID and an explicit --url")
        if args.moe_mode is not None:
            p.error("--moe-mode applies to the native benchmark only")
        url = args.url
        key = os.environ.get("EVON_BENCH_API_KEY", "")
    else:
        url = (
            args.url
            or configured_api_url()
            or Store().setting("local_endpoint", "http://127.0.0.1:18767/v1")
        )
        if url.startswith("https://") and not explicit_api_key():
            p.error("Set the key for the selected remote endpoint")
        key = api_key()
    data = measure(
        url,
        key,
        args.seed,
        args.jobs,
        args.clients,
        args.reference_lines,
        moe_mode=args.moe_mode,
        external_model=args.openai_model,
        reference_effort=args.match_reference,
    )
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps({k: v for k, v in data.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
