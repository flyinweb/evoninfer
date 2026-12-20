"""Score pinned BFCL multiple calls with a 99 percent first-attempt floor."""

import json

import measure_mac_tools as tools
from agent_32k_cases import fingerprint
from check_agent_32k import require

COUNT = 200
MINIMUM = 198


def cohort():
    """Keep the historical 25 first and verify their exact identity."""
    sample = list(tools.items())
    questions, truth = [tools.read_rows(tools.ROOT / p) for p in tools.SOURCES]
    rows = []
    for q, answer in zip(questions, truth, strict=True):
        require(
            q["id"] == answer["id"] and len(answer["ground_truth"]) == 1,
            "Mismatched reference",
        )
        functions = [
            dict(
                f,
                name=f["name"].replace(".", "_"),
                parameters=tools.schema(f["parameters"], tools.TYPES),
            )
            for f in q["function"]
        ]
        require(
            len({f["name"] for f in functions}) == len(functions),
            "Alias collision",
        )
        body = dict(
            sample[0][1],
            messages=q["question"][0],
            tools=tools.tools_for(functions),
        )
        rows.append((q["id"], body, answer["ground_truth"][0]))
    require(
        len({r[0] for r in rows}) == COUNT and rows[::8] == sample,
        "Changed cohort",
    )
    return sample + [r for i, r in enumerate(rows) if i % 8]


def score(rows, expected):
    """Regrade recorded responses. Reject duplicates, missing cases and reordered inputs."""
    require(len(rows) <= COUNT and len(expected) == COUNT, "Wrong cohort size")
    correct = 0
    for row, (key, body, answer) in zip(
        rows, expected[: len(rows)], strict=True
    ):
        require(
            row["id"] == key and row["fixture_sha256"] == fingerprint(body),
            "Changed or repeated input",
        )
        correct += verdict(row, answer) == "pass"
    return dict(
        correct=correct,
        attempted=len(rows),
        required=MINIMUM,
        remaining=COUNT - len(rows),
        eligible=len(rows) == COUNT and correct >= MINIMUM,
    )


def matches(actual, expected):
    """Interpret BFCL object fields as alternative sets, preserving array order."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and fields(actual, expected) == "pass"
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(
                matches(a, e) for a, e in zip(actual, expected, strict=True)
            )
        )
    return tools.equal(actual, expected)


def fields(values, alternatives):
    """Forbid unlisted keys. Empty string among alternatives allows omission."""
    if not isinstance(values, dict) or values.keys() - alternatives.keys():
        return "extra-argument"
    for name, allowed in alternatives.items():
        if name not in values:
            if "" not in allowed:
                return "missing-argument"
        elif not any(matches(values[name], a) for a in allowed):
            return "argument-value"
    return "pass"


def unique(pairs):
    """Reject ambiguous duplicate JSON keys at any depth."""
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate argument")
    return obj


def verdict(row, answer):
    """Separate request failures from malformed calls and incorrect arguments."""
    if "error" in row:
        return "request-error"
    if row.get("finish") != "tool_calls":
        return "no-tool-finish"
    calls = row.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return "call-count"
    call = calls[0]
    try:
        if (
            call["type"] != "function"
            or not isinstance(call["id"], str)
            or not call["id"].strip()
        ):
            return "invalid-call"
        fn = call["function"]
        target, alternatives = next(iter(answer.items()))
        if fn["name"] != target.replace(".", "_"):
            return "function"
        args = json.loads(fn["arguments"], object_pairs_hook=unique)
        return fields(args, alternatives)
    except (KeyError, TypeError, ValueError, RecursionError):
        return "malformed-call"
