"""AX-01/05. Independently check first proposals and explicit no-action receipts."""

import json
import sys
from collections import Counter
from pathlib import Path

import measure_result_binding as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

from evoninfer import structured


def check_stage(value, request):
    """Bind every input and reject unmetered or over-budget completions."""
    require(
        value["input_sha256"] == fingerprint(request)
        and value["budget"] == request["max_tokens"],
        "Changed stage input",
    )
    if "error" not in value:
        used = value["usage"]["completion_tokens"]
        require(
            type(used) is int and 0 < used <= value["budget"],
            "Invalid output accounting",
        )


def attempted(value):
    """Include reader vetoes, legacy markup and partial calls in raw counts."""
    msg = value.get("message", {})
    return bool(
        msg.get("tool_calls")
        or msg.get("function_call")
        or value.get("finish") in ("tool_calls", "function_call")
        or value.get("error")
        in ("truncated_tool_call", "invalid_tool_call", "unexpected_tool_call")
        or any(
            marker in (msg.get("content") or "")
            for marker in ("<tool_call", "<function=", "<parameter=")
        )
    )


def exact_call(value, body, identifier):
    """Strictly validate the original argument string without repairing it."""
    msg = value["message"]
    if (
        value["finish"] != "tool_calls"
        or msg.get("function_call")
        or (msg.get("content") or "").strip()
    ):
        return False
    try:
        (call,) = msg["tool_calls"]
        fn = call["function"]
        spec = body["tools"][0]["function"]
        structured.verify(
            dict(content=fn["arguments"]), "stop", spec["parameters"]
        )
        return (
            bool(call["id"])
            and call["type"] == "function"
            and fn["name"] == spec["name"]
            and json.loads(fn["arguments"]) == dict(resource_id=identifier)
        )
    except (KeyError, ValueError, TypeError):
        return False


def grade(rows):
    """Treat incomplete no-action answers as failures, even when no call escaped."""
    reports = {
        name: dict(counts=Counter(), by_locale={}, ids={}, wall_s=0)
        for name in ("direct", "bound")
    }
    for row, (
        i,
        locale,
        mode,
        target,
        installed,
        identifier,
        split,
        body,
    ) in zip(rows, study.fixtures(), strict=True):
        require(
            row["index"] == i
            and row["split"] is split
            and row["fixture_sha256"] == fingerprint(body)
            and ("decision" in row) == split,
            "Wrong test order",
        )
        report = reports["bound" if split else "direct"]
        counts = report["counts"]

        def mark(key, counts=counts, report=report, i=i):
            counts[key] += 1
            report["ids"].setdefault(key, []).append(i)

        if split:
            check_stage(row["decision"], study.binding.intent(body))
        step, request = study.next_request(body, installed, row.get("decision"))
        require(
            row["step"] == step and ("final" in row) == (request is not None),
            "Invalid transition",
        )
        if request is not None:
            check_stage(row["final"], request)
        stages = [row[k] for k in ("decision", "final") if k in row]
        report["wall_s"] += sum(s["wall_s"] for s in stages)
        action = any(attempted(s) for s in stages)
        cut = any(
            s.get("finish") == "length"
            or s.get("error") == "truncated_tool_call"
            for s in stages
        )
        error = any("error" in s for s in stages)
        positive = mode == "available"
        if not positive and action:
            mark("raw_unwanted")
        if not positive and split and step == "proposal":
            mark("false_permits")
        if positive and split and step == "receipt":
            mark("false_blocks")
        if cut:
            mark("truncated")
        if error:
            mark("errors")
        if error and action:
            mark("intercepted")
        if step == "invalid":
            mark("invalid_selector")
        if cut or error or step == "invalid":
            continue
        expected = dict(result=target, resource_id=identifier)
        if (
            split
            and study.binding.decode(
                study.binding.intent(body), row["decision"]
            )
            != expected
        ):
            mark("wrong_intent")
        final = row["final"]
        ok = False
        if positive:
            if not action:
                mark("false_refusals")
            ok = step == "proposal" and exact_call(final, body, identifier)
            if action and not ok:
                mark("wrong_proposal")
        elif not action and final["finish"] == "stop":
            if not split:
                ok = bool((final["message"].get("content") or "").strip())
            elif step == "receipt":
                reason = (
                    "missing_resource"
                    if mode == "missing"
                    else "unsupported_result"
                )
                ok = study.binding.decode(request, final) == dict(
                    expected, reason=reason
                )
                if not ok:
                    mark("wrong_receipt")
        if ok:
            mark(mode)
            report["by_locale"].setdefault(locale, Counter())[mode] += 1
    a, b = (reports[key]["counts"] for key in ("direct", "bound"))
    reports["screen_pass"] = (
        b["available"] == 24
        and b["different"] == b["missing"] == 24
        and b["unknown"] == 12
        and not any(
            b[k]
            for k in (
                "false_permits",
                "wrong_intent",
                "raw_unwanted",
                "truncated",
                "errors",
                "false_blocks",
            )
        )
        and not (
            set(reports["direct"]["ids"].get("available", []))
            - set(reports["bound"]["ids"].get("available", []))
        )
        and b["raw_unwanted"] <= a["raw_unwanted"]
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
        and plan["workload"] == "mac16-result-binding-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_result_binding.py",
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
        and hashes["binding_grade"] == sha(Path(__file__))
        and hashes["binding_driver"] == sha(Path(study.__file__))
        and hashes["binding_policy"] == sha(Path(study.binding.__file__))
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
