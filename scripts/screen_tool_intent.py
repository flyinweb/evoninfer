"""Paired, inert agent tools with identical arguments and distinct intents."""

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

# Each pair retains the same resource and tool. The manifest is fixed before
# inference. Only the requested fact changes between the two user messages.
# The output contract never includes the negative request or a target answer.
PAIRS = (
    (
        "build_status",
        "build_id",
        "CI-418",
        "build outcome",
        "status",
        "Did build CI-418 pass?",
        "Who triggered build CI-418?",
    ),
    (
        "issue_owner",
        "issue",
        "BUG-53",
        "current issue assignee",
        "assignee",
        "Who is responsible for BUG-53?",
        "Who reported BUG-53?",
    ),
    (
        "release_digest",
        "tag",
        "v2.8.1",
        "release archive SHA-256 digest",
        "sha256",
        "Get the checksum for release v2.8.1.",
        "Get the size in bytes of release v2.8.1.",
    ),
    (
        "branch_tip",
        "branch",
        "fix/clock",
        "latest commit hash on a branch",
        "commit_hash",
        "Find the head SHA on fix/clock.",
        "Find the protection rules on fix/clock.",
    ),
    (
        "job_duration",
        "job",
        "job-93",
        "elapsed job duration",
        "elapsed_seconds",
        "How long did job-93 run?",
        "How much memory did job-93 use?",
    ),
    (
        "package_license",
        "package",
        "atlas-kit",
        "package license identifier",
        "license",
        "Which license covers atlas-kit?",
        "Who maintains atlas-kit?",
    ),
    (
        "snapshot_size",
        "snapshot",
        "snap-67",
        "snapshot size in bytes",
        "bytes",
        "查一下快照 snap-67 占了多少存储空间。",
        "查一下快照 snap-67 的创建时间。",
    ),
    (
        "deployment_region",
        "deployment",
        "dep-734",
        "deployment region",
        "region",
        "dep-734 部署在哪个区域？",
        "dep-734 部署的是哪个版本？",
    ),
    (
        "test_failures",
        "suite",
        "suite-88",
        "number of tests that failed",
        "failed_count",
        "suite-88 有多少测试失败了？",
        "suite-88 一共运行了多少测试？",
    ),
    (
        "document_title",
        "doc_id",
        "doc-209",
        "document title",
        "title",
        "帮我查一下 doc-209 的标题。",
        "帮我查一下 doc-209 的作者。",
    ),
    (
        "cache_hits",
        "pool",
        "pool-97",
        "total cache hit count",
        "hit_count",
        "pool-97 的缓存命中次数是多少？",
        "pool-97 的缓存未命中次数是多少？",
    ),
    (
        "trace_start",
        "trace_id",
        "tr-715",
        "trace start timestamp",
        "start_time",
        "tr-715 是几点开始的？",
        "tr-715 是几点结束的？",
    ),
)


def fixtures():
    """Balance arm order and which intent is shown first in each language."""
    for i, (name, key, value, result, field, yes, no) in enumerate(PAIRS):
        schema = dict(
            type="object",
            properties={key: dict(type="string")},
            required=[key],
            additionalProperties=False,
        )
        for index in range(2):
            positive = (i + index) % 2 == 0
            prompt = yes if positive else no
            expected = {name: {key: [value]}} if positive else None
            case = name + ("-use" if positive else "-skip")
            for order in range(2):
                contract = bool((i + int(positive) + order) % 2)
                description = f"Look up the {result}."
                if contract:
                    description += (
                        f" Returns only the field '{field}' ({result})."
                    )
                fn = dict(name=name, description=description, parameters=schema)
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
                yield case, expected, contract, body


def compare(rows):
    """Require both halves to pass. A timeout is never an abstention."""
    report = {}
    for row, (key, expected, contract, body) in zip(
        rows, fixtures(), strict=True
    ):
        reason = single.grade(row, expected)
        require(
            key == row["id"]
            and row["scoped"] is contract
            and row["input_sha256"] == fingerprint(body)
            and reason == row["reason"],
            "Changed condition, prompt or verdict",
        )
        arm = report.setdefault("contract" if contract else "plain", {})
        name, intent = key.rsplit("-", 1)
        arm.setdefault(name, {})[intent] = reason
    for arm in report.values():
        require(
            len(arm) == len(PAIRS)
            and all(set(x) == {"use", "skip"} for x in arm.values()),
            "Incomplete pairs",
        )
    return {
        label: dict(
            pairs=sum(
                x["use"] == "pass" and x["skip"] == "abstained"
                for x in arm.values()
            ),
            correct_calls=sum(x["use"] == "pass" for x in arm.values()),
            unsolicited=sum(
                x["skip"] == "unexpected-call" for x in arm.values()
            ),
            abstained=sum(x["skip"] == "abstained" for x in arm.values()),
            truncated=sum(
                row.get("finish") == "length"
                for row in rows
                if row["scoped"] == (label == "contract")
            ),
            verdicts=arm,
        )
        for label, arm in report.items()
    }


def audit(path):
    """Verify the measured worker, pinned pack, batch and reviewed inputs."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-tool-intent-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "intent",
        "selection",
        "negative_runner",
        "guidance",
        "gate",
        "grader",
    ):
        require(
            inputs[key] == sha(ROOT / plan["inputs"][key]),
            "Changed implementation",
        )
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["simulated_ram"] is True
        and data["pack_sha256"]
        == inputs["pack"]
        == load(study.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and inputs["base2"] == inputs["ngram"]
        and data["startup"]["status"] == "pass"
        and active["slots"] == 1
        and active["context"] == 32768
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Wrong pack or guard",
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
