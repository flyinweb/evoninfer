"""Cross the user and tool description languages on held-out operations."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import screen_single_tool as single
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha
from screen_tool_policy import guide

from evoninfer import config

STUDY = ROOT / "docs/performance/experiments/mac16-tool-locale"
CASES = STUDY / "operations.json"


def fixtures():
    """Reuse each read-only tool verbatim for the matched use and skip pair."""
    operations = load(CASES)
    for i, op in enumerate(operations):
        name = op["name"]
        key = op["argument"]
        value = op["resource"]
        schema = dict(
            type="object",
            properties={key: dict(type="string")},
            required=[key],
            additionalProperties=False,
        )
        for j in range(2):
            use = (i + j) % 2 == 0
            kind = "use" if use else "skip"
            expected = {name: {key: [value]}} if use else None
            for k in range(2):
                language = ("en", "zh")[(i + k) % 2]
                prompt = op[language][kind]
                require(value in prompt, "Missing resource")
                for order in range(2):
                    chinese = bool(
                        (i + int(use) + int(language == "zh") + order) % 2
                    )
                    description = op["zh" if chinese else "en"]["description"]
                    fn = dict(
                        name=name, description=description, parameters=schema
                    )
                    body = guide(
                        dict(
                            model=config.MODEL,
                            messages=[dict(role="user", content=prompt)],
                            tools=[dict(type="function", function=fn)],
                            user="demo",
                            stream=False,
                            temperature=0,
                            reasoning_effort="off",
                            max_tokens=512,
                        )
                    )
                    yield f"{language}/{name}/{kind}", expected, chinese, body


def compare(rows):
    """Regrade both dimensions and keep mistakes visible by operation."""
    groups = {}
    for row, (key, expected, chinese, body) in zip(
        rows, fixtures(), strict=True
    ):
        reason = single.grade(row, expected)
        require(
            row["id"] == key
            and row["scoped"] is chinese
            and row["input_sha256"] == fingerprint(body)
            and row["reason"] == reason,
            "Changed request or verdict",
        )
        language, name, kind = key.split("/")
        arm = language + ("/zh" if chinese else "/en")
        group = groups.setdefault(arm, dict(verdicts={}, truncated=0))
        group["truncated"] += row.get("finish") == "length"
        pair = group["verdicts"].setdefault(name, {})
        require(kind not in pair, "Repeated operation")
        pair[kind] = reason
    require(len(groups) == 4, "Incomplete design")
    for group in groups.values():
        pairs = group["verdicts"].values()
        require(
            len(pairs) == 10 and all(set(p) == {"use", "skip"} for p in pairs),
            "Incomplete pairs",
        )
        group.update(
            pairs=sum(
                p["use"] == "pass" and p["skip"] == "abstained" for p in pairs
            ),
            correct_calls=sum(p["use"] == "pass" for p in pairs),
            unsolicited=sum(p["skip"] == "unexpected-call" for p in pairs),
            abstained=sum(p["skip"] == "abstained" for p in pairs),
        )
    return groups


def audit(path):
    """Check the original plan and provenance without requiring private weights."""
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-tool-locale-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "locale",
        "operations",
        "selection",
        "negative_runner",
        "guidance",
        "gate",
        "grader",
    ):
        require(
            inputs[key] == sha(ROOT / plan["inputs"][key]),
            "Changed study inputs",
        )
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["host"]["chip"] == "Apple M2 Max"
        and data["host"]["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True
        and data["pack_sha256"]
        == inputs["pack"]
        == load(STUDY.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and inputs["base2"] == inputs["ngram"]
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Changed engine or guard",
    )
    report = compare(data["rows"])
    require(report == data["report"], "Changed totals")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        with (
            patch.object(single, "fixtures", fixtures),
            patch.object(single, "compare", compare),
        ):
            single.run(Path(sys.argv[1]))
