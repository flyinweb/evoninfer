"""Near-window continuation fixtures for a real 1,024-token incremental turn."""

import json

from agent_32k_cases import archive, fixture, sha


def initial(kind, cut):
    """Leave room for a full tool return, a 1K update and 4K of output."""
    messages, tools = fixture(kind)
    text = messages[-1]["content"]
    end = text.index("\nEnd of snapshot.")
    messages[-1]["content"] = text[: end - cut] + text[end:]
    return messages, tools


def update(kind, length):
    """A new CI or Code batch with fresh data and a previous tool receipt."""
    agent = kind == "agent"
    pairs = [
        (f"CI-{8500 + i}", sha(f"check/{i}")[:8])
        if agent
        else (f"rule_{100 + i}.py", f"test_limit_{100 + i}")
        for i in range(20)
    ]
    records = "\n".join(f"{key} -> {value}" for key, value in pairs)
    task = "ticket to revision" if agent else "module to test function"
    return (
        "The following project repository excerpt is background only.\n"
        + archive()[75000 : 75000 + length]
        + "\nEnd background. New verified bindings ("
        + task
        + "):\n"
        + records
        + '\nReturn only a JSON object with two keys. "receipt" must be the exact '
        'receipt string from the last tool. "bindings" must be a JSON object '
        "mapping every left-hand string to the corresponding right-hand string. "
        "Use all 20 bindings in the supplied order. No markdown. Do not call a tool."
    ), dict(pairs)


def unique(entries):
    """Fail before JSON parsing can hide an overwritten binding."""
    if len(entries) != len(dict(entries)):
        raise ValueError("Duplicate key")
    return dict(entries)


def verify(kind, text, receipt):
    """Require the prior observation and the complete new work product."""
    result = json.loads(text, object_pairs_hook=unique)
    _, expected = update(kind, 0)
    if result != dict(receipt=receipt, bindings=expected) or list(
        result["bindings"]
    ) != list(expected):
        raise ValueError("Wrong receipt or bindings")


# Character boundaries calibrated with /apply-template and /tokenize only.
# Admission depends on observed counts, never on the estimated text size.
BOUNDS = {"agent": (477, 1420), "code": (607, 1490)}
