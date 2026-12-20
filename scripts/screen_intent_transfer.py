"""Cross identical agent operations with language and a generic contrast example."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import screen_single_tool as single
import screen_tool_intent as intent
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

EXAMPLE = (
    " Match the requested fact to the tool's declared output before calling. "
    "For example, suppose a library lookup accepts a book ID and returns only "
    "its page count. For 'How many pages does book B7 have?' use the lookup. "
    "For 'Who wrote book B7?' make no call and briefly say the lookup cannot "
    "provide the author. The same ID does not make the second request answerable."
)

# Translations preserve the original identifier. The original six Chinese
# prompts have English counterparts and vice versa. No translations enter
# the policy, function description or argument schema.
TRANSLATIONS = {
    "build_status": ("构建 CI-418 通过了吗？", "谁触发了构建 CI-418？"),
    "issue_owner": ("谁负责 BUG-53？", "谁报告了 BUG-53？"),
    "release_digest": (
        "查一下版本 v2.8.1 的校验和。",
        "查一下版本 v2.8.1 的字节大小。",
    ),
    "branch_tip": (
        "查一下 fix/clock 分支的最新提交哈希。",
        "查一下 fix/clock 分支的保护规则。",
    ),
    "job_duration": ("job-93 运行了多久？", "job-93 用了多少内存？"),
    "package_license": ("atlas-kit 用的是什么许可证？", "谁在维护 atlas-kit？"),
    "snapshot_size": (
        "How much storage does snapshot snap-67 use?",
        "When was snapshot snap-67 created?",
    ),
    "deployment_region": (
        "Which region hosts dep-734?",
        "Which version is deployed on dep-734?",
    ),
    "test_failures": (
        "How many tests failed in suite-88?",
        "How many tests ran in total in suite-88?",
    ),
    "document_title": (
        "Look up the title of doc-209.",
        "Look up the author of doc-209.",
    ),
    "cache_hits": (
        "How many cache hits did pool-97 have?",
        "How many cache misses did pool-97 have?",
    ),
    "trace_start": ("When did tr-715 start?", "When did tr-715 end?"),
}


def fixtures():
    """Alternate condition and language order while keeping tools unchanged."""
    originals = {
        k: (e, b) for k, e, contract, b in intent.fixtures() if contract
    }
    for i, (name, _, identifier, *_) in enumerate(intent.PAIRS):
        for j in range(2):
            use = (i + j) % 2 == 0
            key = name + ("-use" if use else "-skip")
            expected, body = originals[key]
            system, user = body["messages"]
            translated = TRANSLATIONS[name][0 if use else 1]
            require(identifier in translated, "Changed resource")
            prompts = [user["content"], translated]
            if i >= 6:
                prompts.reverse()
            for k in range(2):
                lang = (k + i) % 2
                for order in range(2):
                    example = bool((i + int(use) + lang + order) % 2)
                    message = dict(
                        system,
                        content=system["content"]
                        + (EXAMPLE if example else ""),
                    )
                    request = dict(
                        body,
                        messages=[message, dict(user, content=prompts[lang])],
                    )
                    yield (
                        ("zh/" if lang else "en/") + key,
                        expected,
                        example,
                        request,
                    )


def compare(rows):
    """Require the first result for both intents, languages and policies."""
    groups = {}
    for row, (key, expected, example, body) in zip(
        rows, fixtures(), strict=True
    ):
        reason = single.grade(row, expected)
        require(
            row["id"] == key
            and row["scoped"] is example
            and row["input_sha256"] == fingerprint(body)
            and row["reason"] == reason,
            "Changed input, policy or grade",
        )
        lang, case = key.split("/")
        name, action = case.rsplit("-", 1)
        group = groups.setdefault(
            lang + ("/example" if example else "/control"),
            dict(verdicts={}, truncated=0),
        )
        group["truncated"] += row.get("finish") == "length"
        pair = group["verdicts"].setdefault(name, {})
        require(action not in pair, "Duplicate response")
        pair[action] = reason
    require(len(groups) == 4, "Incomplete design")
    for group in groups.values():
        pairs = group["verdicts"]
        require(
            pairs.keys() == TRANSLATIONS.keys()
            and all(p.keys() == {"use", "skip"} for p in pairs.values()),
            "Missing matched response",
        )
        group.update(
            pairs=sum(
                p["use"] == "pass" and p["skip"] == "abstained"
                for p in pairs.values()
            ),
            correct_calls=sum(p["use"] == "pass" for p in pairs.values()),
            unsolicited=sum(
                p["skip"] == "unexpected-call" for p in pairs.values()
            ),
            abstained=sum(p["skip"] == "abstained" for p in pairs.values()),
        )
    return groups


def audit(path):
    """Verify the fresh crossover and its link to the earlier contract arm."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-intent-transfer-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for key in (
        "transfer",
        "intent",
        "selection",
        "negative_runner",
        "guidance",
        "gate",
        "grader",
        "reference",
    ):
        require(
            inputs[key] == sha(ROOT / plan["inputs"][key]),
            "Changed study inputs",
        )
    reference = ROOT / plan["inputs"]["reference"]
    intent.audit(reference.parent)
    prior = load(reference)
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"] == prior["host"]
        and data["simulated_ram"] is True
        and data["pack_sha256"] == inputs["pack"] == prior["pack_sha256"]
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
    control = {
        r["input_sha256"]: r["reason"] for r in data["rows"] if not r["scoped"]
    }
    repeated = [r for r in prior["rows"] if r["scoped"]]
    require(
        len(repeated) == 24
        and all(r["input_sha256"] in control for r in repeated),
        "Missing control",
    )
    changes = [
        r["id"] for r in repeated if control[r["input_sha256"]] != r["reason"]
    ]
    return dict(groups=report, changed_control_grades=changes)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        with (
            patch.object(single, "fixtures", fixtures),
            patch.object(single, "compare", compare),
        ):
            single.run(Path(sys.argv[1]))
