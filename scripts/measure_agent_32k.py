"""Run the 32K Agent and Code study through an isolated local streaming API."""

import argparse
import json
import os
import secrets
import selectors
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from agent_32k_cases import (
    KINDS,
    MIN_INPUT,
    RESERVE,
    WINDOW,
    apply,
    fingerprint,
    fixture,
    payload,
)
from perf_journal import save

from evoninfer import config, hardware, memory, selfcheck
from evoninfer.store import Store


def ask(client, body, row):
    """Measure client wall time, including prefill, until the complete SSE terminator."""
    row["input_sha256"] = fingerprint(body)
    row["reserve"] = body["max_tokens"]
    started = time.perf_counter()
    done = False
    content, calls, usage, stats = "", [], {}, {}
    try:
        with client.stream(
            "POST", "/v1/chat/completions", json=body
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    done = True
                    break
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise ValueError("stream-error")
                if chunk.get("usage"):
                    usage, stats = (
                        chunk["usage"],
                        chunk.get("nanoattention", {}),
                    )
                for choice in chunk.get("choices", []):
                    if choice.get("finish_reason"):
                        row["finish"] = choice["finish_reason"]
                    delta = choice["delta"]
                    if delta.get("content") or delta.get("tool_calls"):
                        row.setdefault(
                            "first_visible_s", time.perf_counter() - started
                        )
                    content += delta.get("content") or ""
                    for part in delta.get("tool_calls", []):
                        calls.append(
                            {k: v for k, v in part.items() if k != "index"}
                        )
    finally:
        row.update(wall_s=time.perf_counter() - started, done=done)
    row.update(
        prompt=usage.get("prompt_tokens", 0),
        output=usage.get("completion_tokens", 0),
        cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
        prefill_s=stats.get("prefill_seconds"),
        decode_s=stats.get("decode_seconds"),
        proposed=stats.get("speculative_proposed"),
        accepted=stats.get("speculative_accepted"),
    )
    if (
        not done
        or not row["output"]
        or not MIN_INPUT <= row["prompt"] <= WINDOW - RESERVE
    ):
        raise ValueError("missing stream or outside the 32K input band")
    return content.strip(), calls


def run_case(client, case, save_progress):
    """Grade one operation, its receipt and a conversation follow-up."""
    kind = case["kind"]
    messages, tools = fixture(kind)
    for step in ("action", "receipt", "recall"):
        row = dict(step=step)
        case["calls"].append(row)
        text, calls = ask(client, payload(kind, messages, tools), row)
        save_progress()
        if step == "action":
            if len(calls) != 1 or row.get("finish") != "tool_calls":
                raise ValueError("expected exactly one tool call")
            fn = calls[0]["function"]
            row.update(tool=fn["name"], arguments=json.loads(fn["arguments"]))
            outcome = apply(kind, row["tool"], row["arguments"])
            messages.extend(
                [
                    dict(role="assistant", content=text, tool_calls=calls),
                    dict(
                        role="tool",
                        tool_call_id=calls[0]["id"],
                        name=fn["name"],
                        content=json.dumps(outcome),
                    ),
                ]
            )
        else:
            row["answer"] = text[:256]
            if calls or row.get("finish") != "stop":
                raise ValueError("unexpected tool or truncated reply")
            if step == "receipt":
                if json.loads(text) != outcome:
                    raise ValueError("incorrect receipt")
                messages.extend(
                    [
                        dict(role="assistant", content=text),
                        dict(
                            role="user",
                            content="Repeat only the receipt string from the last tool result. No quotes or formatting. Do not call any tool.",
                        ),
                    ]
                )
            elif text != outcome["receipt"]:
                raise ValueError("incorrect recall")
    case["passed"] = True


@contextmanager
def server(tier, target_only, arm, *, expected_draft=None):
    """Use the product launcher, with a private state directory and a synthetic RAM input."""
    if expected_draft is None:
        expected_draft = tier >= 64 and not target_only
    with tempfile.TemporaryDirectory() as temp, socket.socket() as sock:
        root = Path(temp)
        (root / "models").symlink_to(config.state_dir() / "models")
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        token = secrets.token_urlsafe(32)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("NANO_", "EVONINFER_"))
        }
        env.update(EVONINFER_HOME=temp, EVONINFER_API_KEY=token)
        args = [
            sys.executable,
            __file__,
            "--worker",
            str(tier),
            "serve",
            "--context",
            str(WINDOW),
            "--port",
            str(port),
            "--slots",
            "1",
        ]
        if target_only:
            args.append("--no-draft")
        proc = subprocess.Popen(
            args, env=env, stdout=subprocess.PIPE, text=True
        )
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(600):
                    raise TimeoutError("startup")
                ready = proc.stdout.readline()
            receipts = Store(root / "workspace.sqlite3").setting(
                selfcheck.HISTORY, []
            )
            if receipts:
                arm["startup"] = receipts[0]
            if not ready or not receipts:
                raise ValueError("worker startup failed")
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                headers={
                    "Authorization": "Bearer " + token,
                    "X-Evoninfer-Trace": "on",
                },
                timeout=600,
                trust_env=False,
            ) as client:
                info = client.get("/nano/diagnostics").raise_for_status().json()
                active = arm["startup"]["active"]
                if (
                    arm["startup"]["status"] != "pass"
                    or json.loads(ready)["report_id"] != arm["startup"]["id"]
                    or info["runtime_id"] != arm["startup"]["runtime_id"]
                    or active["context"] != WINDOW
                    or active["slots"] != 1
                    or active["dflash"] != expected_draft
                    or active["engine_limit_bytes"] != tier * 3 // 4 << 30
                ):
                    raise ValueError("active configuration mismatch")
                yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(40)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def worker():
    """Run the local CLI with isolated inputs for this arm."""
    from evoninfer import cli, paged_model

    size = int(sys.argv[2])
    actual = hardware.identity()
    if size << 30 != actual["ram_bytes"]:
        hardware.identity = lambda: dict(actual, ram_bytes=size << 30)
    # Only this isolated study child may evaluate an unqualified reader window.
    if size in (16, 32):
        paged_model.MAX_CONTEXT = WINDOW
    return cli.main(sys.argv[3:])


def main():
    """Run every planned profile and keep incomplete observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--this-mac", action="store_true")
    args = parser.parse_args()
    host = hardware.identity()
    actual = host["ram_bytes"] >> 30
    if args.output.exists() or actual not in (16, 32, 64, 96):
        parser.error("Choose a new output file on a supported Mac.")
    arms = (
        [(actual, False)]
        if args.this_mac
        else [(64, True), (64, False), (96, False), (32, False), (16, False)]
    )
    if not args.this_mac and (
        actual != 96
        or host["chip"] != "Apple M2 Max"
        or host["gpu_cores"] != 38
    ):
        parser.error(
            "The reference sweep requires the 96 GiB M2 Max. Use --this-mac."
        )
    data = dict(
        schema="evoninfer.agent-code-32k.v1",
        host=host,
        window=WINDOW,
        mode="physical" if args.this_mac else "reference",
        arms=[],
    )

    def persist():
        save(args.output, data)

    for size, control in arms:
        arm = dict(
            tier=size,
            control=control,
            simulated_ram=size != actual,
            experimental_window=size < 64,
            cases=[],
        )
        data["arms"].append(arm)
        persist()
        print(
            "Starting",
            size,
            "target only" if control else "automatic",
            flush=True,
        )
        try:
            if memory.pressure() != 1:
                raise ValueError("memory pressure before startup")
            with server(size, control, arm) as client:
                for kind in KINDS:
                    case = dict(kind=kind, passed=False, calls=[])
                    arm["cases"].append(case)
                    persist()
                    try:
                        run_case(client, case, persist)
                    except Exception as exc:
                        case["error"] = str(exc)[:160]
                    finally:
                        persist()
                    arm["guard"] = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    print(
                        size,
                        kind,
                        case["passed"],
                        case.get("error", ""),
                        [
                            (c.get("prompt"), round(c.get("wall_s", 0), 2))
                            for c in case["calls"]
                        ],
                        flush=True,
                    )
                    persist()
                    if arm["guard"]["blocked"] or memory.pressure() != 1:
                        raise ValueError("memory guard or system pressure")
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print("Failed", size, arm["error"], flush=True)
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker())
    main()
