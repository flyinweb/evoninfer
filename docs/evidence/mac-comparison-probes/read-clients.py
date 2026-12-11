"""Ask two local clients to recover the same random receipt from a disposable file."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def main():
    """Run one read-only fixture against each locally configured client."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", required=True, help="Dedicated loopback EvonInfer /v1 URL"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = args.url.rstrip("/")
    if urlsplit(url).hostname != "127.0.0.1" or not url.endswith("/v1"):
        parser.error("Use a dedicated local server on 127.0.0.1.")
    key = os.environ["EVONINFER_API_KEY"]

    def api(path, method="GET", data=None):
        req = Request(
            url[:-3] + path,
            method=method,
            data=data,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        with urlopen(req, timeout=10) as reply:
            return json.load(reply)

    model = api("/v1/models")["data"][0]["id"]
    api("/evoninfer/tracing", "PUT", b'{"enabled":true}')
    receipt = "EV-" + secrets.token_hex(6).upper()
    prompt = (
        "Read receipt.txt and reply with only the exact receipt in that file."
    )
    clients = {
        "Aider": [
            "uv",
            "run",
            "--no-project",
            "--with",
            "aider-chat==0.86.2",
            "--python",
            "3.12",
            "aider",
            "--model",
            "openai/" + model,
            "--chat-mode",
            "ask",
            "--read",
            "receipt.txt",
            "--no-git",
            "--no-show-model-warnings",
            "--no-analytics",
            "--no-check-update",
            "--no-pretty",
            "--no-stream",
            "--yes-always",
            "--message",
            prompt,
        ],
        "Pi": [
            sys.executable,
            "-m",
            "evoninfer",
            "pi",
            "--api-url",
            url,
            "--",
            "--mode",
            "json",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--tools",
            "read",
            "--thinking",
            "off",
            "--print",
            prompt,
        ],
    }
    report = {
        "purpose": "One functional file-read check per client. Aider receives the file as read-only context. Pi has a read tool.",
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "receipt": receipt,
        "prompt": prompt,
        "pi_version": subprocess.check_output(
            ["pi", "--version"], text=True
        ).strip(),
        "aider_version": "0.86.2",
        "cases": [],
    }
    for client, cmd in clients.items():
        existing = {r["id"] for r in api("/evoninfer/traces")["items"]}
        with tempfile.TemporaryDirectory() as work:
            fixture = Path(work) / "receipt.txt"
            fixture.write_text(receipt + "\n")
            env = dict(
                os.environ,
                OPENAI_API_BASE=url,
                OPENAI_API_KEY=key,
                LITELLM_LOCAL_MODEL_COST_MAP="True",
                DO_NOT_TRACK="1",
                PI_OFFLINE="1",
                UV_OFFLINE="1",
            )
            call = subprocess.run(
                cmd,
                cwd=work,
                env=env,
                text=True,
                capture_output=True,
                timeout=180,
            )
            read = False
            if client == "Pi":
                events = [
                    json.loads(s)
                    for s in call.stdout.splitlines()
                    if s.startswith("{")
                ]
                read = any(
                    e.get("type") == "tool_execution_end"
                    and e.get("toolName") == "read"
                    and not e.get("isError")
                    for e in events
                )
                messages = [
                    e["message"]
                    for e in events
                    if e.get("type") == "message_end"
                    and e["message"].get("role") == "assistant"
                ]
                reply = (
                    "".join(x.get("text", "") for x in messages[-1]["content"])
                    if messages
                    else ""
                )
            else:
                reply = next(
                    (
                        s.strip()
                        for s in call.stdout.splitlines()
                        if s.strip() == receipt
                    ),
                    "",
                )
            traces = [
                r
                for r in api("/evoninfer/traces")["items"]
                if r["id"] not in existing
            ]
            report["cases"].append(
                {
                    "client": client,
                    "exit": call.returncode,
                    "receipt_matched": reply.strip() == receipt,
                    "read_tool_observed": read,
                    "file_sha256": hashlib.sha256(
                        fixture.read_bytes()
                    ).hexdigest(),
                    "requests": [
                        {
                            k: r.get(k)
                            for k in (
                                "id",
                                "route",
                                "status",
                                "total_ms",
                                "input_tokens",
                                "output_tokens",
                            )
                        }
                        for r in reversed(traces)
                    ],
                }
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
