"""AX-01/05 diagnostic for schema-aware first-turn generation on the expert IQ1 pack."""

import re
import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac_tools as tools
import screen_mixed_tools as mixed
import screen_tool_abstention as negative
import screen_tool_policy as policy
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import sha
from screen_quantized_peers import detail

from evoninfer.tool_grounding import grounded_request

BASE = policy.guide
MEASURE = mixed.measure
ALGEBRA = re.compile(
    r"\b(?:function|expression|polynomial|equation|formula)\b", re.I
)
POWER = re.compile(r"[a-zA-Z0-9)]\s*\^\s*[-+]?\d")
QUOTED = re.compile(r"""(?:^|\s)(?:"[^"\n]+"|'[^'\n]+'|“[^”\n]+”)""")
MATH = (
    " For a mathematical expression string, follow any explicit format in "
    "the tool or request. Otherwise use ** for exponentiation and spaces "
    "around binary addition and subtraction. Preserve variable names."
)


def compile_request(body):
    """Select a policy from input features alone. Never inspect or edit a reply."""
    if body.get("response_format"):
        return body
    guided = BASE(body)
    if guided is body:
        return body
    prompt = body["messages"][0]["content"]
    if not isinstance(prompt, str):
        return body
    if QUOTED.search(prompt):
        guided = grounded_request(body)
    if POWER.search(prompt) and any(
        spec.get("type") == "string"
        and ALGEBRA.search(spec.get("description", ""))
        for tool in body["tools"]
        for spec in tool["function"]["parameters"]
        .get("properties", {})
        .values()
    ):
        system, user = guided["messages"]
        return dict(
            guided,
            messages=[dict(system, content=system["content"] + MATH), user],
        )
    return guided


def holdout():
    """Use previously unmeasured single-tool irrelevance IDs, same output budget."""
    path = tools.ROOT / negative.FILE
    require(sha(path) == negative.DIGEST, "Negative input changed")
    items = tools.read_rows(path)
    require(len(items) == 240, "Negative cohort size changed")
    for index in range(7, 240, 8):
        item = items[index]
        key = item["id"]
        require(key == f"irrelevance_{index}", "Negative ID changed")
        (fn,) = item["function"]
        function = dict(
            fn,
            name=fn["name"].replace(".", "_"),
            parameters=tools.schema(fn["parameters"], tools.TYPES),
        )
        yield (
            key,
            dict(
                model=negative.config.MODEL,
                messages=item["question"][0],
                tools=tools.tools_for([function]),
                user="demo",
                stream=False,
                temperature=0,
                reasoning_effort="off",
                max_tokens=160,
            ),
        )


def measure(client, options, data, persist, check, *, full):
    """Never retry or dispatch. Preserve the complete negative answer."""
    MEASURE(client, options, data, persist, check, full=full)
    rows = data["negatives"] = []
    for key, body in holdout():
        row = dict(id=key, input_sha256=fingerprint(body))
        rows.append(row)
        try:
            response = client.post("/v1/chat/completions", json=body)
            (choice,) = response.raise_for_status().json()["choices"]
            row.update(
                finish=choice["finish_reason"], message=choice["message"]
            )
        except Exception as exc:
            row["error"] = detail(exc)
        row["reason"] = negative.verdict(row)
        persist()
        print(key, row["reason"], flush=True)
        check()
        require(
            len(rows) < 3 or not all("error" in r for r in rows[-3:]),
            "Transport errors",
        )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        with patch.object(policy, "guide", compile_request):
            raise SystemExit(policy.worker())
    with (
        patch.object(mixed, "__file__", __file__),
        patch.object(mixed, "measure", measure),
    ):
        mixed.main("expert", Path(sys.argv[1]))
