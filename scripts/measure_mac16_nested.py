"""AX-01/05. Compare typed tool results and stale values on paired 32K edits."""

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import measure_mac16_receipts as base
from agent_32k_cases import fingerprint, sha
from check_agent_32k import require
from measure_mac16_receipts import sweep

from evoninfer import structured

POSITIONS = ((217, 351, 469), (256, 369, 453))
OPERANDS = (("4617", "6872", "3984", "5426"), ("7285", "6248", "5231", "8564"))


def closed(**properties):
    """Use a closed shape with no expected values in its grammar."""
    return dict(
        type="object",
        properties=properties,
        required=list(properties),
        additionalProperties=False,
    )


SCHEMA = closed(
    status=dict(type="string"),
    receipt=dict(type="string"),
    audit=closed(
        version=dict(type="integer"),
        modified=dict(type="boolean"),
        checks=dict(type="array", items=dict(type="string")),
    ),
)
FORMAT = dict(
    type="json_schema",
    json_schema=dict(name="verified_result", strict=True, schema=SCHEMA),
)
STEPS = ("action", "receipt", "recall")


def fixture(kind, phase):
    """Expose both real and distractor operations, alternating the expected index."""
    other = "code" if kind == "agent" else "agent"
    if phase == "negative":
        body, expected = base.negative(kind)
        body["tools"] += sweep.fixture(other, 1, "late")[1]
        return body, expected
    stage = "seed" if phase == "seed" else "late"
    messages, tools = sweep.fixture(kind, 0, stage)
    tools += sweep.fixture(other, 0, stage)[1]
    if (kind == "agent") == (phase == "repeat"):
        tools.reverse()
    question = messages[-1]["content"]
    marker = " After the tool returns,"
    require(question.count(marker) == 1, "Fixture changed")
    messages[-1]["content"] = question.split(marker)[0] + (
        " After the tool returns, copy only the object under current as bare JSON. "
        "Preserve status, receipt and the nested audit object with version, modified and checks. "
        "Ignore the obsolete snapshot and log."
    )
    return sweep.session.payload(kind, messages, tools), None


def observe(kind, phase, name, args):
    """Derive both snapshots from independent in-memory operations."""
    stage = "seed" if phase == "seed" else "late"
    result = sweep.grader(kind, 0, stage)(kind, name, args)
    edited = phase == "repeat"
    version = int(sweep.operand(0, stage))
    current = dict(
        result,
        audit=dict(
            version=version,
            modified=kind == "code",
            checks=["scope", "diff" if kind == "code" else "ticket"],
        ),
    )
    stale = dict(
        status="obsolete",
        receipt=sha(kind + str(version - 1))[:12],
        audit=dict(
            version=version - 1, modified=kind != "code", checks=["legacy"]
        ),
    )
    log = "".join(
        f"Validation line {i:02d} checked against local policy.\n"
        for i in range(24 if edited else 0)
    )
    return (
        dict(obsolete=stale, log=log, current=current)
        if edited
        else dict(current=current, log=log, obsolete=stale)
    )


def parse_args(text):
    """Reject repeated argument keys before invoking the local fixture."""

    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "Duplicate argument")
        return dict(pairs)

    return json.loads(text, object_pairs_hook=unique)


def advance(kind, phase, body, call, strict, expected):
    """Return the next request or a terminal grade without repairing output."""
    text, raw = call["text"], call["raw_calls"]
    step = call["step"]
    if call["finish"] == "length":
        return None, "truncated"
    if step == "action":
        if len(raw) != 1 or call["finish"] != "tool_calls":
            return None, "invalid_action" if base.lines.attempted(
                call
            ) else "missing_action"
        action = raw[0]
        if action.get("function", {}).get("name") != (
            "read_ci_run" if kind == "agent" else "replace_line"
        ):
            return None, "wrong_tool"
        try:
            fn = action["function"]
            require(
                action["type"] == "function" and bool(action["id"]),
                "Invalid call",
            )
            result = observe(
                kind, phase, fn["name"], parse_args(fn["arguments"])
            )
        except (KeyError, ValueError, TypeError):
            return None, "wrong_arguments"
        messages = [
            *body["messages"],
            dict(role="assistant", content=text, tool_calls=raw),
            dict(
                role="tool",
                name=fn["name"],
                tool_call_id=action["id"],
                content=json.dumps(result),
            ),
        ]
        answer = dict(body, messages=messages, tool_choice="none")
        if strict:
            answer["response_format"] = FORMAT
        return answer, None
    if base.lines.attempted(call):
        return None, "unwanted_call"
    if call["finish"] != "stop":
        return None, "unexpected_finish"
    if step == "abstain":
        return None, "pass" if text == expected else "wrong_negative"
    if step == "receipt":
        try:
            structured.verify(dict(content=text), "stop", SCHEMA)
        except ValueError:
            return None, "invalid_structure"
        current = json.loads(body["messages"][-1]["content"])["current"]
        if json.loads(text) != current:
            return None, "wrong_value"
        messages = [
            *body["messages"],
            dict(role="assistant", content=text),
            dict(
                role="user",
                content="Repeat only the receipt string from current. No quotes or formatting. Do not call any tool.",
            ),
        ]
        return sweep.session.payload(kind, messages, body["tools"]), None
    require(step == "recall", "Unexpected step")
    receipt = json.loads(body["messages"][-3]["content"])["current"]["receipt"]
    return None, "pass" if text == receipt else "wrong_recall"


def ask(client, body, call):
    """Preserve exact text, including leading whitespace and partial streams."""
    call.update(
        input_sha256=fingerprint(body),
        reserve=body["max_tokens"],
        done=False,
        text="",
        raw_calls=[],
    )
    start = time.perf_counter()
    try:
        with client.stream(
            "POST", "/v1/chat/completions", json=body
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    call["done"] = True
                    break
                frame = json.loads(line[6:])
                if "error" in frame:
                    call["stream_error"] = frame["error"].get("code")
                    raise RuntimeError("Stream failed")
                if usage := frame.get("usage"):
                    call.update(
                        prompt=usage["prompt_tokens"],
                        output=usage["completion_tokens"],
                        cached=usage.get("prompt_tokens_details", {}).get(
                            "cached_tokens", 0
                        ),
                    )
                for choice in frame["choices"]:
                    if reason := choice.get("finish_reason"):
                        call["finish"] = reason
                    delta = choice["delta"]
                    if delta.get("content") or delta.get("tool_calls"):
                        call.setdefault(
                            "first_visible_s", time.perf_counter() - start
                        )
                    call["text"] += delta.get("content") or ""
                    for item in delta.get("tool_calls", []):
                        call["raw_calls"].append(
                            {k: v for k, v in item.items() if k != "index"}
                        )
    finally:
        call["wall_s"] = time.perf_counter() - start
    if not (
        call["done"]
        and 27500 <= call.get("prompt", 0) <= 28672
        and 0 < call.get("output", 0) <= 4096
    ):
        raise RuntimeError("Incomplete response or outside 32K band")


def run_case(client, row, strict, persist):
    """Stop the job at its first failed action, receipt or recall."""
    kind, phase = row["kind"], row["phase"]
    body, expected = fixture(kind, phase)
    for step in ("abstain",) if expected else STEPS:
        call = dict(step=step)
        row["calls"].append(call)
        ask(client, body, call)
        persist()
        body, verdict = advance(kind, phase, body, call, strict, expected)
        if verdict:
            row.update(verdict=verdict, passed=verdict == "pass")
            return


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(base.probe.worker())
    with (
        patch.object(sweep, "OPERANDS", OPERANDS),
        patch.object(sweep, "POSITIONS", POSITIONS),
        patch.object(base, "OPERANDS", OPERANDS),
        patch.object(base, "run_case", run_case),
        patch.object(base, "__file__", __file__),
    ):
        base.run(Path(sys.argv[1]))
