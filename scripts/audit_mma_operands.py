"""AX-01/05. Offline ceiling for literal evidence on frozen first-call proposals."""

import json
import math
import re
import sys
from pathlib import Path

import check_compiled_fields as base
from check_agent_32k import require
from check_frozen_mma import audit
from perf_journal import ROOT, load, save

FROZEN = (
    ROOT
    / "docs/performance/experiments/mac16-frozen-mma/attempts/20261219T200338Z-e61636d7"
)


def literal(value, source):
    """Test the literal-copy hypothesis. Do not infer units, dates or defaults."""
    if isinstance(value, dict):
        return bool(value) and all(literal(v, source) for v in value.values())
    if isinstance(value, list):
        return bool(value) and all(literal(v, source) for v in value)
    if isinstance(value, str):
        text = value.strip()
        left, right = r"(?<!\w)", r"(?!\w)"
    elif type(value) is int or (type(value) is float and math.isfinite(value)):
        text = str(value)
        left, right = r"(?<![\w.+-])(?<!\d,)", r"(?!\w|[.,]\d)"
    elif type(value) is bool:
        text = json.dumps(value)
        left, right = r"(?<!\w)", r"(?!\w)"
    else:
        return False
    return bool(
        text
        and re.search(
            left + re.escape(text.casefold()) + right, source.casefold()
        )
    )


def missing(body, calls):
    """Collect required names only. Never dispatch, rewrite or consult labels."""
    (call,) = calls
    fn = call["function"]
    (tool,) = [
        t["function"]
        for t in body["tools"]
        if t["function"]["name"] == fn["name"]
    ]
    args = json.loads(fn["arguments"], object_pairs_hook=base.gate.unique)
    source = "\n".join(
        m["content"] for m in body["messages"] if m["role"] == "user"
    )
    return [
        k
        for k in tool["parameters"].get("required", [])
        if k not in args or not literal(args[k], source)
    ]


def run():
    """Regrade every case before quantifying false refusals and remaining risks."""
    checks = audit(FROZEN)
    data = load(FROZEN / "cases.json")
    rows = []
    for r, (key, body, answer) in zip(
        data["tools"], base.gate.cohort(), strict=True
    ):
        require(key == r["id"], "Wrong ID")
        absent = missing(body, r["tool_calls"]) if r.get("tool_calls") else None
        rows.append(
            dict(
                id=key,
                missing=absent,
                correct=base.gate.verdict(r, answer) == "pass",
            )
        )
    negatives = []
    for r, (key, body) in zip(
        data["negatives"], base.trial.holdout(), strict=True
    ):
        calls = r.get("message", {}).get("tool_calls")
        negatives.append(
            dict(
                id=key,
                reason=r["reason"],
                missing=missing(body, calls) if calls else None,
            )
        )
    valid = [r for r in rows if r["correct"]]
    require(
        len(valid) == checks["score"]["correct"]
        and len(rows) == 200
        and len(negatives) == 30,
        "Wrong cohorts",
    )
    report = dict(
        original=len(valid),
        retained=sum(r["missing"] == [] for r in valid),
        false_refusals=[r["id"] for r in valid if r["missing"] != []],
        raw_negative=checks["raw_negative"],
        reader_intercepts=base.blocked(data["negatives"]),
        would_block=[r["id"] for r in negatives if r["missing"]],
        would_miss=[r["id"] for r in negatives if r["missing"] == []],
        dispatched=0,
    )
    return dict(report=report, positive=rows, negative=negatives)


if __name__ == "__main__":
    result = run()
    if sys.argv[1] == "--audit":
        require(result == load(Path(sys.argv[2])), "Changed result")
    else:
        save(Path(sys.argv[1]), result)
    print(json.dumps(result["report"], indent=2))
