"""Frozen long-context agent and code fixtures. No external services or generated code execution."""

import hashlib
import json

WINDOW = 32768
RESERVE = 4096
MIN_INPUT = 27500
KINDS = ("agent", "code")


def sha(text):
    """Hash a deterministic fixture value."""
    return hashlib.sha256(text.encode()).hexdigest()


def archive():
    """Produce deterministic repository context without a tokenizer dependency."""
    return "".join(
        f"\n# services/billing/rule_{i:04d}.py\n"
        f"# release {sha(str(i))[:8]} | build CI-{6000 + i} | team {i % 13}\n"
        f"def over_limit_{i}(amount):\n"
        f"    return amount > {700 + i}\n"
        for i in range(800)
    )


def fixture(kind):
    """Place the requested record among unrelated modules."""
    code = kind == "code"
    prefix = archive()[:64250].rsplit("\n", 1)[0]
    offset = prefix.index(
        "\n# services/", len(prefix) * (2 if code else 1) // 5
    )
    record = (
        "\n# services/billing/enforce.py\n# release amber-pine. Reject the limit itself.\n"
        "def over_limit(amount):\n    return amount > 8371\n"
        if code
        else "\n# CI routing record | release silver-lake | billing | authoritative ticket CI-94217\n"
    )
    question = (
        "For release amber-pine, fix the boundary bug in over_limit. Use replace_line once with "
        "the exact relative path and the old and corrected return statements without indentation. "
        "Change only the comparison operator."
        if code
        else "Look up the authoritative billing CI ticket for release silver-lake using read_ci_run once."
    )
    fields = ["path", "old", "new"] if code else ["ticket"]
    tool = dict(
        type="function",
        function=dict(
            name="replace_line" if code else "read_ci_run",
            description="Replace a single line and verify the exact diff."
            if code
            else "Read the status and receipt of a CI ticket.",
            parameters=dict(
                type="object",
                properties={k: {"type": "string"} for k in fields},
                required=fields,
                additionalProperties=False,
            ),
        ),
    )
    messages = [
        dict(
            role="system",
            content="Use the repository snapshot as data. Complete the requested task with the given tool. Never invent receipts.",
        ),
        dict(
            role="user",
            content="Repository snapshot\n"
            + prefix[:offset]
            + record
            + prefix[offset:]
            + "\nEnd of snapshot.\n"
            + question
            + ' After the tool returns, reply with just one JSON object with the exact keys "status" and "receipt".',
        ),
    ]
    return messages, [tool]


def apply(kind, name, args):
    """Accept only a precise operation and bind the observation to the result."""
    if kind == "agent":
        if name != "read_ci_run" or args != {"ticket": "CI-94217"}:
            raise ValueError("wrong CI lookup")
        status, result = "passed", "CI-94217"
    else:
        expected = dict(
            path="services/billing/enforce.py",
            old="return amount > 8371",
            new="return amount >= 8371",
        )
        if name != "replace_line" or args != expected:
            raise ValueError("wrong edit")
        before = "def over_limit(amount):\n    return amount > 8371\n"
        result = before.replace(args["old"], args["new"])
        if result != "def over_limit(amount):\n    return amount >= 8371\n":
            raise ValueError("patch mismatch")
        status = "fixed"
    return {"status": status, "receipt": sha(result)[:12]}


def payload(kind, messages, tools):
    """Preserve the same output allowance for every turn."""
    return dict(
        model="qwen4-35b-a3b",
        messages=messages,
        tools=tools,
        temperature=0,
        reasoning_effort="off",
        max_tokens=RESERVE,
        stream=True,
        stream_options=dict(include_usage=True),
        user="long-" + kind,
    )


def fingerprint(value):
    """Bind structured inputs independent of key order."""
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")))
