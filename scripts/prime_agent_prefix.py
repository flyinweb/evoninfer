"""Precompute a private, static agent prefix on the local EvonInfer server."""

import argparse
import json
from pathlib import Path

from evoninfer import config
from evoninfer.connection import Connection


def prime_request(template):
    """Accept a single system message and static options, never a transcript."""
    allowed = {
        "messages",
        "prompt_cache_key",
        "tools",
        "tool_choice",
        "reasoning_effort",
        "response_format",
        "user",
    }
    if not isinstance(template, dict) or template.keys() - allowed:
        raise ValueError(
            "Expected a static agent template without extra fields"
        )
    key = template.get("prompt_cache_key")
    if not isinstance(key, str) or not key.strip() or len(key) > 256:
        raise ValueError("Specify the same prompt_cache_key as the agent")
    messages = template.get("messages")
    if not (
        isinstance(messages, list)
        and len(messages) == 1
        and isinstance(messages[0], dict)
        and messages[0].get("role") == "system"
        and isinstance(messages[0].get("content"), str)
        and messages[0]["content"].strip()
        and messages[0].keys() <= {"role", "content", "name"}
    ):
        raise ValueError("Supply only one static system message")
    return dict(
        template,
        model=config.MODEL,
        messages=[
            *messages,
            {"role": "user", "content": "Reply only with the digits 42."},
        ],
        temperature=0,
        max_tokens=16,
        stream=False,
    )


def prime(connection, template):
    """Run a synthetic turn and report counters without executing generated tools."""
    body = prime_request(template)
    before = connection.request("/nano/diagnostics").get("agent_prefix", {})
    if not before.get("enabled"):
        raise ValueError(
            "Enable GGUF prefix persistence on the local server first"
        )
    result = connection.request(
        "/v1/chat/completions", "POST", body, timeout=300
    )
    after = connection.request("/nano/diagnostics")["agent_prefix"]
    usage = result["usage"]
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "reused_tokens": usage.get("prompt_tokens_details", {}).get(
            "cached_tokens", 0
        ),
        **{
            field: after[field] - before[field]
            for field in ("writes", "reads", "failures")
        },
    }


def main():
    """Use only the local owner endpoint, with proxies and redirects disabled."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("--port", default=config.API_PORT, type=int)
    args = parser.parse_args()
    try:
        connection = Connection(
            f"http://127.0.0.1:{args.port}/v1", config.api_key()
        )
        report = prime(connection, json.loads(args.template.read_text()))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Prefix preparation failed: {exc}\n")
    print(json.dumps(report))
    if report["failures"] or not (
        report["writes"] or report["reads"] or report["reused_tokens"] >= 512
    ):
        parser.exit(
            1,
            "No eligible prefix was saved or reused. Check the system and tool prefix length.\n",
        )


if __name__ == "__main__":
    main()
