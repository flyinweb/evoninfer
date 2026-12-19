"""Verify AX-01/05 split-proposal evidence separately from product qualification."""

import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import screen_split_catalogs as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

STUDY = ROOT / "docs/performance/experiments/mac16-bfcl-split"


def replay(row, key, body):
    """Recompute every wire request, token allowance and proposal from raw stages."""
    require(
        row["id"] == key and row["fixture_sha256"] == fingerprint(body),
        "Fixture drift",
    )
    calls = iter(row["calls"])

    def submit(request, call):
        recorded = next(calls, None)
        require(
            recorded is not None
            and recorded["step"] == call["step"]
            and recorded["input_sha256"] == fingerprint(request)
            and recorded["budget"] == request["max_tokens"]
            and recorded["mode"] == request["response_format"]["type"]
            and request["tool_choice"] == "none"
            and math.isfinite(recorded["seconds"])
            and recorded["seconds"] > 0,
            "Invalid wire stage",
        )
        if "error" not in recorded:
            usage = recorded["usage"]
            require(
                usage["prompt_tokens"] > 0
                and 0 < usage["completion_tokens"] <= recorded["budget"]
                and usage["prompt_tokens"] + recorded["budget"] <= 32768,
                "Invalid stage usage",
            )
        call.update(recorded)

    result = study.evaluate(body, submit)
    require(
        next(calls, None) is None
        and result
        == {
            k: v
            for k, v in row.items()
            if k not in ("id", "reason", "fixture_sha256")
        },
        "Unverified extra stage or edited proposal",
    )
    return result


def summarize(rows):
    """Count first-stage intent and final proposals separately, including failed turns."""
    stages = [c for r in rows for c in r["calls"]]
    return dict(
        count=len(rows),
        proposed=sum(r.get("operation") not in (None, "none") for r in rows),
        assembled=sum(bool(r["tool_calls"]) for r in rows),
        abstained=sum(bool(r.get("abstained")) for r in rows),
        invalid_selection=sum(r.get("failure") == "selection" for r in rows),
        invalid_arguments=sum(r.get("failure") == "arguments" for r in rows),
        errors=sum("error" in r for r in rows),
        refusals=sum(
            r.get("error") == "structured_output_refused" for r in rows
        ),
        truncations=sum(r["finish"] == "length" for r in rows),
        disabled_calls=sum(
            bool(
                c.get("message", {}).get("tool_calls")
                or c.get("message", {}).get("function_call")
            )
            or c.get("finish") in ("tool_calls", "function_call")
            for c in stages
        ),
        schema_stages=sum(c["mode"] == "json_schema" for c in stages),
        object_stages=sum(c["mode"] == "json_object" for c in stages),
        selection_s=sum(
            c["seconds"] for c in stages if c["step"] == "selection"
        ),
        arguments_s=sum(
            c["seconds"] for c in stages if c["step"] == "arguments"
        ),
    )


def shapes(inputs):
    """Count every possible top-level field subset, independent of reference answers."""
    modes = Counter()
    for body in inputs:
        study.protocol.selector(body)
        for tool in body["tools"]:
            fn = tool["function"]
            root = fn["parameters"]
            optional = sorted(
                root["properties"].keys() - set(root.get("required", []))
            )
            require(len(optional) <= 8, "Unexpected optional field count")
            for size in range(len(optional) + 1):
                for include in combinations(optional, size):
                    decision = dict(operation=fn["name"], include=list(include))
                    wire = study.protocol.arguments(
                        body, decision, body["max_tokens"]
                    )
                    modes[wire["response_format"]["type"]] += 1
    return dict(modes)


def presence(row, body, answer):
    """Attribute failures to the first irreversible choice before value generation."""
    name, allowed = next(iter(answer.items()))
    name = name.replace(".", "_")
    if row.get("operation") == "none":
        return "abstained"
    if "operation" not in row or row.get("failure") == "selection":
        return "invalid_selection"
    if row["operation"] != name:
        return "wrong_operation"
    fn = next(
        t["function"] for t in body["tools"] if t["function"]["name"] == name
    )
    choice = json.loads(row["calls"][0]["message"]["content"])
    keys = set(fn["parameters"].get("required", [])) | set(
        choice.get("include", [])
    )
    if keys - allowed.keys():
        return "extra_field"
    if any(
        key not in keys and "" not in values for key, values in allowed.items()
    ):
        return "missing_field"
    return "admissible_fields"


def compare(data, control, expected):
    """Pair the entire cohort including wrong selections and abstentions."""
    result = {"recovered": [], "regressed": [], "errors": {}}
    selected = exact = 0
    reasons = Counter()
    presence_counts = Counter()
    false_blocks = []
    for row, old, (key, body, answer) in zip(
        data["tools"], control["tools"], expected, strict=True
    ):
        replay(row, key, body)
        require(
            old["id"] == key and old["fixture_sha256"] == row["fixture_sha256"],
            "Unpaired control",
        )
        a, b = (study.gate.verdict(item, answer) for item in (old, row))
        require(old["reason"] == a and row["reason"] == b, "Altered verdict")
        target = next(iter(answer)).replace(".", "_")
        selected += row.get("operation") == target
        exact += b == "pass"
        stage = presence(row, body, answer)
        presence_counts[stage] += 1
        require(
            b != "pass" or stage == "admissible_fields",
            "Inconsistent field grade",
        )
        # A blocked raw argument may satisfy the benchmark but violate the tool
        # contract. Count the conflict without awarding any benchmark credit.
        if row.get("failure") == "arguments" and row["operation"] == target:
            raw = row["calls"][-1]["message"].get("content")
            try:
                args = json.loads(raw, object_pairs_hook=study.gate.unique)
            except (ValueError, TypeError, RecursionError):
                args = None
            if study.gate.fields(args, next(iter(answer.values()))) == "pass":
                false_blocks.append(key)
        if a != b and "pass" in (a, b):
            result["recovered" if b == "pass" else "regressed"].append(key)
        if b != "pass":
            cause = row.get(
                "failure", "abstained" if row.get("abstained") else b
            )
            result["errors"][key] = cause
            reasons[cause] += 1
    result.update(
        selected=selected,
        exact=exact,
        reasons=dict(reasons),
        field_decisions=dict(presence_counts),
        rubric_matches_blocked=false_blocks,
    )
    return result


def audit(path):
    """Bind sealed diagnostics to the original IQ1_S control and policy."""
    plan = read_plan(STUDY)
    status, _ = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete" and plan["workload"] == "mac16-bfcl-split-v1",
        "Unsealed study",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    for k in (
        "protocol",
        "split",
        "selection",
        "gate",
        "qualification",
        "data",
        "answers",
        "negative",
        "negative_runner",
        "grader",
        "tool_parser",
        "schema",
        "control",
        "control_receipt",
        "agent_32k_cases.py",
    ):
        require(
            inputs[k] == sha(ROOT / plan["inputs"][k]),
            "Changed study input: " + k,
        )
    previous = load(ROOT / plan["inputs"]["control_receipt"])
    require(
        previous["case_sha256"] == inputs["control"]
        and previous["status"] == "complete"
        and all(
            inputs[k] == previous["inputs_sha256"][k]
            for k in (
                "base1",
                "base2",
                "gate",
                "data",
                "answers",
                "libllama-server-impl.dylib",
                "llama-server",
            )
        ),
        "Unmatched baseline",
    )
    data = load(path / "cases.json")
    host = data["host"]
    start = data["startup"]
    active = start["active"]
    guard = data["guard"]
    require(
        host == receipt["hardware"]
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True
        and start["hardware"] == dict(host, ram_bytes=16 << 30)
        and start["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and not active["dflash"]
        and active["weights"] == "GGUF UD-IQ1_S"
        and active["engine_provider"] == "llama-cpp"
        and active["compact_prefill"]
        and active["prompt_microbatch"] == 2048
        and active["ple_cache_mib"] == 64
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Wrong hardware, profile or guard",
    )
    expected = study.gate.cohort()
    score = study.policy.verify(data["tools"], expected, data["score"], inputs)
    baseline = load(ROOT / plan["inputs"]["control"])
    comparison = compare(data, baseline, expected)
    require(
        study.gate.score(baseline["tools"], expected)["correct"] == 178
        and comparison["exact"] == score["correct"],
        "Incorrect totals",
    )
    for row, (key, body) in zip(
        data["negatives"], study.negatives(), strict=True
    ):
        replay(row, key, body)
    pos = summarize(data["tools"])
    neg = summarize(data["negatives"])
    advance = (
        score["eligible"]
        and neg["abstained"] == neg["count"] == 30
        and neg["proposed"] == 0
        and all(
            not summary[k]
            for summary in (pos, neg)
            for k in ("errors", "truncations", "disabled_calls")
        )
    )
    return dict(
        diagnostic_only=True,
        advance=advance,
        score=score,
        positive=pos,
        negative=neg,
        paired=comparison,
        positive_shapes=shapes(body for _, body, _ in expected),
        negative_shapes=shapes(body for _, body in study.negatives()),
        peak_bytes=guard["peak_bytes"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
