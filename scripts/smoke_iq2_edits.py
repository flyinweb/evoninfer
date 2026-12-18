"""Qualify literal IQ2 edits via an isolated source CLI with real hardware facts."""

import argparse
import json
import os
import secrets
import selectors
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import httpx
from agent_32k_cases import fixture, payload
from check_agent_32k import require, validate_case
from measure_agent_32k import ask, run_case
from measure_iq2_spacing import run

from evoninfer import config, paged_model, selfcheck
from evoninfer.store import Store


@contextmanager
def serve(mode):
    """Use the public CLI without a hardware override or a study worker."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "models").symlink_to(config.state_dir() / "models")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        token = secrets.token_urlsafe(32)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("NANO_", "EVONINFER_"))
        }
        env.update(EVONINFER_HOME=temp, EVONINFER_API_KEY=token)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "evoninfer",
                "serve",
                "--port",
                str(port),
                "--gguf-prefill",
                mode,
                "--total-mib",
                "24576",
            ],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                require(selector.select(300), "Timed out waiting for startup")
                ready = proc.stdout.readline()
            require(ready, "CLI failed before startup")
            report = Store(root / "workspace.sqlite3").setting(
                selfcheck.HISTORY, []
            )[0]
            active = report["active"]
            require(
                json.loads(ready)["report_id"] == report["id"]
                and report["status"] == "pass"
                and active["context"] == 32768
                and active["weights"] == paged_model.BALANCED
                and active["engine_limit_bytes"] == 24 << 30
                and active["slots"] == 1
                and active["experimental_window"]
                and active["recurrent_checkpoints"] == 2
                and active["prompt_microbatch"] == paged_model.IQ2_BATCHES[mode]
                and active["ple_cache_mib"] == 64
                and not active["compact_prefill"]
                and not active["dflash"],
                "Unexpected startup report",
            )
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
                require(
                    info["runtime_id"] == report["runtime_id"], "Wrong runtime"
                )
                print("IQ2 32K source CLI self-check passed", flush=True)
                yield client
                info = client.get("/nano/diagnostics").raise_for_status().json()
                require(
                    not info["memory_guard"]["blocked"], "Memory guard blocked"
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(40)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def request(keep):
    """Change the language, file, whitespace width, fields and edit operation."""
    messages, tools = fixture("code")
    start = messages[1]["content"].split("\nEnd of snapshot.")[0]
    start = start.replace(
        "# services/billing/enforce.py\n# release amber-pine. Reject the limit itself.\n"
        "def over_limit(amount):\n    return amount > 8371",
        "// lib/network/retry.ts\nfunction allowRetry(attempt: number) {\n"
        "  return attempt < 3;\n}",
    )
    require("function allowRetry" in start, "missing network source")
    directive = (
        "Include the two leading spaces in both strings."
        if keep
        else "Omit the leading spaces from both strings."
    )
    messages[1]["content"] = (
        start
        + "\nEnd of snapshot.\nUse update_source once to raise the retry limit in "
        "allowRetry from 3 to 5. Provide the relative filename, the original "
        "return statement and the replacement, including the semicolon. "
        + directive
    )
    fn = tools[0]["function"]
    fn.update(
        name="update_source", description="Change exactly one source statement."
    )
    fields = ["filename", "before", "after"]
    fn["parameters"].update(
        properties={key: {"type": "string"} for key in fields}, required=fields
    )
    return dict(payload("code", messages, tools), user=f"typescript-{keep}")


def check(client, keep):
    """Check literal strings from the public SSE response without running code."""
    row = {}
    _, calls = ask(client, request(keep), row)
    require(
        row["cached"] == 0 and row["finish"] == "tool_calls",
        "Expected cold tool call",
    )
    require(len(calls) == 1, "Expected one edit")
    fn = calls[0]["function"]
    args = json.loads(fn["arguments"])
    indent = "  " if keep else ""
    expected = {
        "filename": "lib/network/retry.ts",
        "before": indent + "return attempt < 3;",
        "after": indent + "return attempt < 5;",
    }
    print(
        "TypeScript", keep, row["prompt"], row["cached"], repr(args), flush=True
    )
    require(
        fn["name"] == "update_source" and args == expected, "Wrong literal edit"
    )


def main():
    """Exercise three-turn Python workflows and independent TypeScript actions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=tuple(paged_model.IQ2_BATCHES),
        default=paged_model.IQ2_MODE,
    )
    with serve(parser.parse_args().profile) as client:
        edit = dict(kind="code", calls=[], passed=False)
        run_case(client, edit, lambda: None)
        validate_case(edit)
        require(edit["calls"][0]["cached"] == 0, "Expected a cold Python edit")
        print("Python statement and receipt verified", flush=True)
        control = dict(kind="code", policy="preserve", passed=False, calls=[])
        run(client, control, lambda: None)
        print("Python four-space line and receipt verified", flush=True)
        for keep in (False, True):
            check(client, keep)


if __name__ == "__main__":
    main()
