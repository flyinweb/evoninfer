"""AX-01/05. Replay immutable first proposals through offline evidence checks."""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import check_compiled_fields as original
import tool_accuracy as gate
import tool_qualification as policy
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, save

STUDY = ROOT / "docs/performance/experiments/mac16-action-evidence"
CHECKS = ("shape", "strings", "scalars")


def literal(value, prompt):
    """Match a complete lexical span without treating 5 as evidence for 50."""
    text = (
        value if isinstance(value, str) else json.dumps(value, allow_nan=False)
    )
    text = " ".join(text.casefold().split())
    source = " ".join(prompt.casefold().split())
    if not text:
        return False
    if type(value) in (int, float):
        return bool(
            re.search(
                r"(?<![\w.+-])" + re.escape(text) + r"(?!\w|\.\d)", source
            )
        )
    return bool(re.search(r"(?<!\w)" + re.escape(text) + r"(?!\w)", source))


def inspect(value, node, prompt, path="$", required=True):
    """Yield the weakest check rejecting a field. This is a schema subset."""
    kind = node.get("type")
    valid = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": type(value) is bool,
        "integer": type(value) is int,
        "number": type(value) is int
        or (type(value) is float and math.isfinite(value)),
    }
    if not valid.get(kind):
        yield "shape", path, "type"
        return
    if "enum" in node and not any(
        gate.tools.equal(value, option) for option in node["enum"]
    ):
        yield "shape", path, "enum"
    if "maximum" in node and value > node["maximum"]:
        yield "shape", path, "maximum"
    if kind == "object":
        fields = node.get("properties", {})
        needed = set(node.get("required", []))
        for key in sorted(needed - value.keys()):
            yield "shape", f"{path}.{key}", "missing"
        for key, item in value.items():
            if key not in fields:
                yield "shape", f"{path}.{key}", "unknown"
            else:
                yield from inspect(
                    item,
                    fields[key],
                    prompt,
                    f"{path}.{key}",
                    required and key in needed,
                )
    elif kind == "array":
        for i, item in enumerate(value):
            yield from inspect(
                item, node["items"], prompt, f"{path}[{i}]", required
            )
    elif required and not literal(value, prompt):
        yield "strings" if kind == "string" else "scalars", path, "no-literal"


def screen(body, call):
    """Use only wire-visible inputs. Never receive a fixture ID or oracle."""
    fn = call["function"]
    schemas = {
        t["function"]["name"]: t["function"]["parameters"]
        for t in body["tools"]
    }
    if fn["name"] not in schemas:
        return [("shape", "$", "operation")]
    try:
        values = json.loads(fn["arguments"], object_pairs_hook=gate.unique)
    except (ValueError, TypeError):
        return [("shape", "$", "json")]
    return list(
        inspect(values, schemas[fn["name"]], body["messages"][0]["content"])
    )


def mismatch(value, options):
    """Describe a rejected field without applying transformations to scoring."""
    for option in options:
        if isinstance(value, str) and isinstance(option, str):
            if value.casefold() == option.casefold():
                return "case"
            if "".join(value.split()) == "".join(option.split()):
                return "spacing"
            if "^" in value and value.replace("^", "**") == option:
                return "exponent-notation"
        if (
            type(value) in (int, float)
            and type(option) in (int, float)
            and value == 100 * option
        ):
            return "factor-100"
    return "other-value"


def field_errors(call, answer):
    """Only after grading, enumerate every wrong field on the selected operation."""
    values = json.loads(
        call["function"]["arguments"], object_pairs_hook=gate.unique
    )
    expected = next(iter(answer.values()))
    errors = {}
    for name, allowed in expected.items():
        if name not in values:
            if "" not in allowed:
                errors[name] = "missing"
        elif not any(gate.matches(values[name], opt) for opt in allowed):
            errors[name] = mismatch(values[name], allowed)
    for name in values.keys() - expected.keys():
        errors[name] = "extra"
    return errors


def classify(row, body, answer=None):
    """Leave incomplete responses outside the hypothetical dispatch checks."""
    positive = answer is not None
    verdict = (
        gate.verdict(row, answer)
        if positive
        else original.trial.negative.verdict(row)
    )
    require(row["reason"] == verdict, "Verdict drift")
    result = dict(id=row["id"], positive=positive, verdict=verdict)
    calls = row.get("message", row).get("tool_calls")
    if not calls or row.get("finish") != "tool_calls":
        return result
    require(len(calls) == 1, "Expected one complete proposal")
    result["issues"] = screen(body, calls[0])
    if positive and verdict in (
        "argument-value",
        "missing-argument",
        "extra-argument",
    ):
        result["fields"] = field_errors(calls[0], answer)
        require(result["fields"], "Unexplained field error")
    return result


def evaluate(rows, level):
    """Report counterfactual losses separately from actual reader behavior."""
    caught, missed, lost, other = [], [], [], []
    correct = sum(r["verdict"] == "pass" for r in rows)
    for row in rows:
        if "issues" not in row:
            continue
        reject = any(
            CHECKS.index(reason) <= level for reason, _, _ in row["issues"]
        )
        if not row["positive"]:
            (caught if reject else missed).append(row["id"])
        elif reject:
            (lost if row["verdict"] == "pass" else other).append(row["id"])
    return dict(
        rejected_correct=lost,
        rejected_incorrect=other,
        caught_visible=caught,
        missed_visible=missed,
        retained_correct=correct - len(lost),
        screen_pass=not lost and not missed and correct >= policy.MINIMUM,
    )


def replay():
    """Require the reviewed 230 verdicts and both original near-window jobs."""
    inputs = read_plan(STUDY)["inputs"]
    path = ROOT / inputs["source"]
    audit = original.audit(path.parent)
    require(audit == load(ROOT / inputs["reviewed"]), "Changed baseline")
    data = load(path)
    rows = [
        classify(row, body, answer)
        for row, (_, body, answer) in zip(
            data["tools"], gate.cohort(), strict=True
        )
    ]
    rows.extend(
        classify(row, body)
        for row, (_, body) in zip(
            data["negatives"], original.trial.holdout(), strict=True
        )
    )
    require(
        len(rows) == len({r["id"] for r in rows}) == 230, "Incomplete replay"
    )
    require(
        sum("issues" in r and not r["positive"] for r in rows)
        == audit["negatives"]["counts"]["unexpected-call"],
        "Incomplete visible calls",
    )
    return dict(
        scope="Offline counterfactuals. No generation, dispatch or qualification.",
        score=audit["score"],
        positive=dict(Counter(r["verdict"] for r in rows if r["positive"])),
        wrong_fields=dict(
            Counter(
                reason for r in rows for reason in r.get("fields", {}).values()
            )
        ),
        negative=audit["negatives"]["counts"],
        raw_negative=audit["raw_negative"],
        reader_blocked_positive=audit["blocked_positive"],
        reader_blocked_negative=audit["blocked_negative"],
        positive_truncations=audit["positive_truncations"],
        checks={key: evaluate(rows, i) for i, key in enumerate(CHECKS)},
        cases=rows,
    )


if __name__ == "__main__":
    save(Path(sys.argv[1]), replay())
