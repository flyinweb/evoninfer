"""Check real SDK transports, an optional Pi read and an aligned long prefix."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from openai import OpenAI

from nanoagent import config
from nanoagent.benchmark import common_checkpoint
from nanoagent.connection import Connection
from nanoagent.store import Store


def verify_pi(url):
    """Exercise a live read-only tool in an isolated Pi session."""
    receipt = secrets.token_hex(8)
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "receipt.txt").write_text(receipt)
        opts = [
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
            "Use your read tool on receipt.txt. Return only the receipt you read.",
        ]
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "nanoagent",
                "pi",
                "--api-url",
                url,
                "--",
                *opts,
            ],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        events = [
            json.loads(line)
            for line in run.stdout.splitlines()
            if line.startswith("{")
        ]
        assert any(
            e.get("type") == "tool_execution_start"
            and e.get("toolName") == "read"
            for e in events
        )
        assert any(
            e.get("type") == "tool_execution_end"
            and not e.get("isError", False)
            for e in events
        )
        messages = [
            e["message"]
            for e in events
            if e.get("type") == "message_end"
            and e["message"].get("role") == "assistant"
        ]
        assert any(
            receipt in p.get("text", "") for p in messages[-1]["content"]
        )


def check_prefix(c):
    """Measure a fresh cross-conversation block hit and verify the oracle answer."""
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(
        str(config.model_path("target")),
        local_files_only=True,
        trust_remote_code=False,
    )
    t.chat_template = (
        config.model_path("target") / "chat_template.jinja"
    ).read_text()
    user = "prefix-check-" + secrets.token_hex(5)
    doc = "The release receipt is CEDAR. Answer only CEDAR.\n" + "\n".join(
        f"Package {i:04} passed its integration test. No change to the receipt."
        for i in range(340)
    )
    doc += "\nActive release receipt code: CEDAR. Reply with the uppercase code alone."
    inputs = [
        [{"role": "system", "content": doc}, {"role": "user", "content": q}]
        for q in (
            "Lane A. Return only the uppercase receipt code.",
            "Lane B. Return only the uppercase receipt code.",
        )
    ]
    ids = [
        t.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for messages in inputs
    ]
    expected = common_checkpoint(ids[0], ids[1], 2048)
    results = []
    for index, messages in enumerate([*inputs, inputs[1]]):
        raw = c.chat.completions.create(
            model=config.MODEL,
            messages=messages,
            user=user if index < 2 else user + "-cold-control",
            max_tokens=64,
            extra_body={"reasoning_effort": "off"},
        )
        result = raw.model_dump()
        results.append(
            {
                "answer": raw.choices[0].message.content.strip(),
                "hit": result["nanoattention"]["static_prefix_reused"],
                "prefill_s": result["nanoattention"]["prefill_seconds"],
                "tokens": raw.usage.prompt_tokens,
            }
        )
    assert (
        expected >= 2048
        and results[0]["hit"] == 0
        and results[1]["hit"] == expected
        and results[2]["hit"] == 0
    ), (expected, results)
    assert all(row["answer"] == "CEDAR" for row in results), results
    return {"expected": expected, "calls": results}


def main():
    """Write numerical evidence while discarding prompts and API credentials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url")
    parser.add_argument("--pi", action="store_true")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = (
        args.url
        or os.environ.get("NANOAGENT_API_URL")
        or Store().setting("local_endpoint")
    )
    if (
        not url
        or url.startswith("https://")
        and not os.environ.get("NANOATTENTION_API_KEY")
    ):
        parser.error("Supply a server URL and its dedicated credential")
    key = config.api_key()
    c = OpenAI(
        api_key=key,
        base_url=url,
        timeout=600,
        max_retries=0,
        default_headers={"X-Nano-Trace": "on"},
    )
    result = {"model": c.models.list().data[0].id}
    prompt = "Reply only with the integer result of 6 times 7."
    chat = dict(
        model=config.MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=128,
        extra_body={"reasoning_effort": "off"},
    )
    assert (
        c.chat.completions.create(**chat).choices[0].message.content.strip()
        == "42"
    )
    parts = list(
        c.chat.completions.create(
            **chat, stream=True, stream_options={"include_usage": True}
        )
    )
    assert (
        "".join(
            p.choices[0].delta.content or "" for p in parts if p.choices
        ).strip()
        == "42"
        and parts[-1].usage
    )
    response = dict(
        model=config.MODEL,
        input=prompt,
        store=False,
        reasoning={"effort": "none"},
        max_output_tokens=128,
    )
    assert c.responses.create(**response).output_text.strip() == "42"
    with c.responses.stream(**response) as stream:
        assert stream.get_final_response().output_text.strip() == "42"
    result["sdk_transports"] = [
        "chat",
        "chat_stream",
        "responses",
        "responses_stream",
    ]
    if args.pi:
        verify_pi(url)
        result["pi_file_read"] = True
    if args.prefix:
        result["cross_conversation_prefix"] = check_prefix(c)
    result["hardware"] = Connection(url, key).request("/nano/diagnostics")[
        "hardware"
    ]
    with (config.build_dir() / "native/bin/nano").open("rb") as binary:
        result["native_sha256"] = hashlib.file_digest(
            binary, "sha256"
        ).hexdigest()
    result["tested_at"] = round(time.time())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
