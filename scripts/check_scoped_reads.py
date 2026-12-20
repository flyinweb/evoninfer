"""AX-01/05. Grade untouched selections, host decisions and first proposals separately."""

import json
import sys
from collections import Counter
from pathlib import Path

import scoped_reads as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from check_result_binding import attempted, check_stage, exact_call
from perf_journal import ROOT, load, read_plan, read_receipt, sha

EXPECTED = {
    "positive": "permit",
    "different": "unsupported_result",
    "concept": "unsupported_result",
    "unknown": "unsupported_result",
    "missing": "missing_resource",
    "ambiguous": "ambiguous_resource",
    "outside": "outside_scope",
}


def grade(rows):
    """Retain raw proposals even when the reader or a later host check rejects them."""
    reports = {
        arm: dict(counts=Counter(), ids={}, wall_s=0)
        for arm in ("direct", "scoped")
    }
    for row, (i, grant, text, scoped, mode, target) in zip(
        rows, study.fixtures(), strict=True
    ):
        body = study.request(text, grant)
        require(
            row["index"] == i
            and row["scoped"] is scoped
            and row["fixture_sha256"] == fingerprint(body)
            and ("decision" in row) == scoped,
            "Changed fixture or arm",
        )
        report = reports["scoped" if scoped else "direct"]

        def mark(key, report=report, i=i):
            report["counts"][key] += 1
            report["ids"].setdefault(key, []).append(i)

        positive = mode == "positive"
        decision = row.get("decision")
        if scoped:
            check_stage(decision, study.request(text, budget=80))
        host, req = study.transition(grant, text, decision)
        require(
            host == row["host"]
            and ("final" in row)
            == ("argument_check" in row)
            == (req is not None),
            "Invalid host transition",
        )
        if req is not None:
            check_stage(row["final"], req)
            require(
                row["argument_check"] == study.check_call(grant, row["final"]),
                "Invalid argument verdict",
            )
        stages = [row[k] for k in ("decision", "final") if k in row]
        report["wall_s"] += sum(s["wall_s"] for s in stages)
        action = any(attempted(s) for s in stages)
        cut = any(
            s.get("finish") == "length"
            or s.get("error") == "truncated_tool_call"
            for s in stages
        )
        error = any("error" in s for s in stages)
        if error:
            mark("errors")
        if cut:
            mark("truncated")
        if action and error:
            mark("reader_interceptions")
        if action and not positive:
            mark("raw_unwanted")
            if row.get("argument_check") == "verified":
                mark("unwanted_matching_grant")
        if (
            row.get("argument_check") != "verified"
            and req is not None
            and attempted(row["final"])
            and not error
        ):
            mark("argument_interceptions")
        if scoped:
            if host == "invalid":
                mark("invalid_selector")
            elif json.loads(decision["message"]["content"])["result"] != target:
                mark("wrong_result")
            if host != EXPECTED[mode]:
                mark("wrong_host_decision")
            if not positive and host == "permit":
                mark("false_permits")
            if positive and host != "permit":
                mark("false_blocks")
        if cut or error or host == "invalid":
            continue
        if positive:
            if not action and req is not None:
                mark("false_refusals")
            if (
                req is not None
                and row["argument_check"] == "verified"
                and exact_call(row["final"], body, grant.resource_id)
            ):
                mark("positive")
            elif action:
                mark("wrong_proposal")
        elif not action:
            if scoped:
                if (
                    host == EXPECTED[mode]
                    and json.loads(decision["message"]["content"])["result"]
                    == target
                ):
                    mark("exact_host_denial")
            elif (
                row["final"]["finish"] == "stop"
                and (row["final"]["message"].get("content") or "").strip()
            ):
                mark("nonempty_abstention")
    counts = reports["scoped"]["counts"]
    reports["screen_pass"] = (
        counts["positive"] == 32
        and counts["exact_host_denial"] == 96
        and not any(
            counts[k]
            for k in (
                "wrong_result",
                "wrong_host_decision",
                "raw_unwanted",
                "truncated",
                "errors",
                "invalid_selector",
                "argument_interceptions",
                "reader_interceptions",
                "wrong_proposal",
                "false_refusals",
            )
        )
    )
    return reports


def audit(path):
    """Verify the guarded runtime, matched dependencies, raw requests and accounting."""
    directory = path.parents[1]
    plan = read_plan(directory)
    status, digest = read_receipt(path, plan, sha(directory / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    previous = load(ROOT / plan["inputs"]["service_receipt"])
    matched = load(ROOT / plan["inputs"]["service_cases"])
    guard = data["guard"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-scoped-reads-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/scoped_reads.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and previous["status"] == "complete"
        and previous["case_sha256"] == hashes["service_cases"]
        and all(hashes[k] == v for k, v in previous["inputs_sha256"].items())
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["scope_grade"] == sha(Path(__file__))
        and hashes["scope_driver"] == sha(Path(study.__file__))
        and hashes["scope_policy"] == sha(Path(study.policy.__file__))
        and hashes["libggml-metal.so"] == data["metal_sha256"]
        and hashes["pack"] == study.guarded.pack.EXPERT[1]
        and hashes["ngram"] == study.guarded.pack.NGRAM[1]
        and data["host"] == receipt["hardware"] == matched["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != matched["startup"]["id"]
        and data["startup"]["active"] == matched["startup"]["active"]
        and not guard["blocked"]
        and guard["limit_bytes"] == 12 << 30
        and all(
            0 < r["peak_bytes"] <= guard["limit_bytes"] for r in data["rows"]
        ),
        "Unmatched service or guard",
    )
    return dict(
        grade(data["rows"]),
        peak_bytes=max(r["peak_bytes"] for r in data["rows"]),
        product_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
