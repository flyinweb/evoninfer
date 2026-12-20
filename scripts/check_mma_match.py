"""AX-03/04. Compare complete API captures without rewriting the frozen record."""

import json
import sys
from datetime import datetime
from pathlib import Path

import check_guarded_mma as guarded
from agent_32k_cases import apply, fingerprint, fixture, payload
from check_agent_32k import require
from check_mac16_delta import grade_execution
from check_stable_mac16 import audit as original
from check_stable_mac16 import validate_primer
from mac16_delta_cases import unique
from measure_frozen_mma import REFERENCE
from perf_journal import ROOT, load, read_plan, read_receipt, sha
from qualify_frozen_mma import trace_comparison


def grade_capture(data):
    """Rebuild cold requests, including the per-process random tool call ID."""
    for case in data["cold"] + data["warm"]:
        for row in case["calls"]:
            require(
                isinstance(row["text"], str)
                and isinstance(row["parts"], list)
                and row["done"] is True,
                "Missing generated content or tool stream",
            )
    for case in data["cold"]:
        kind = case["kind"]
        messages, tools = fixture(kind)
        action, receipt, recall = case["calls"]
        (part,) = action["parts"]
        fn = part["function"]
        args = json.loads(fn["arguments"], object_pairs_hook=unique)
        require(
            part["type"] == "function"
            and part["id"]
            and fn["name"] == action["tool"]
            and fingerprint(args) == fingerprint(action["arguments"]),
            "Tool stream differs from parsed action",
        )
        outcome = apply(kind, fn["name"], args)
        messages.extend(
            [
                dict(
                    role="assistant",
                    content=action["text"],
                    tool_calls=action["parts"],
                ),
                dict(
                    role="tool",
                    tool_call_id=part["id"],
                    name=fn["name"],
                    content=json.dumps(outcome),
                ),
            ]
        )
        require(
            receipt["input_sha256"]
            == fingerprint(payload(kind, messages, tools))
            and not receipt["parts"]
            and receipt["text"] == receipt["answer"]
            and fingerprint(
                json.loads(receipt["text"], object_pairs_hook=unique)
            )
            == fingerprint(outcome),
            "Unbound tool receipt",
        )
        messages.extend(
            [
                dict(role="assistant", content=receipt["text"]),
                dict(
                    role="user",
                    content="Repeat only the receipt string from the last tool result. No quotes or formatting. Do not call any tool.",
                ),
            ]
        )
        require(
            recall["input_sha256"]
            == fingerprint(payload(kind, messages, tools))
            and not recall["parts"]
            and recall["text"] == recall["answer"] == outcome["receipt"],
            "Unbound recall",
        )


def wire(data):
    """Retain all whitespace, including leading and trailing content deltas."""
    result = {}
    for mode in ("cold", "warm"):
        for case in data[mode]:
            for row in case["calls"]:
                raw = row["wire_text"]
                require(
                    isinstance(raw, str) and raw.strip() == row["text"],
                    "Inconsistent stream",
                )
                result["/".join((mode, case["kind"], row["step"]))] = raw
    require(len(result) == 12, "Incomplete wire capture")
    return result


def read_arm(path, is_control):
    """Bind the runtime, capture code, hardware, dispatch and weight provenance."""
    study = path.parents[1]
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    baseline = load(REFERENCE / "receipt.json")
    require(
        status == "complete"
        and digest
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and 0 <= receipt["command_cpu"]["host_busy_fraction"] <= 0.60
        and all(
            receipt[k]["pressure"] == "Normal"
            for k in ("conditions_before", "conditions_after")
        )
        and hashes["frozen_receipt"] == sha(REFERENCE / "receipt.json")
        and hashes["frozen_cases"] == baseline["case_sha256"]
        and all(
            hashes[k] == v
            for k, v in baseline["inputs_sha256"].items()
            if is_control or k != "libggml-metal.so"
        )
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        ),
        "Changed source, incomplete attempt or host contention",
    )
    data = load(path / "cases.json")
    require(
        "error" not in data
        and data["mapped_pack"] is True
        and data["startup"]["active"]
        == load(REFERENCE / "cases.json")["startup"]["active"],
        "Changed active settings or missing shards",
    )
    arm = "reference" if is_control else "guarded"
    require(
        plan["workload"] == "mac16-stream-" + arm + "-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_mma_stream.py",
            "{output}",
            arm,
        ]
        and data["metal_sha256"] == hashes["libggml-metal.so"]
        and data["pack_sha256"] == hashes["pack"]
        and hashes["stream"] == sha(ROOT / "scripts/measure_mma_stream.py")
        and hashes["match_grade"] == sha(Path(__file__))
        and data["primer"]["wire_text"].strip() == data["primer"]["text"],
        "Unexpected reader or capture",
    )
    if is_control:
        require(
            data["variant"] == "mma"
            and data["sparse_dispatch"] == [2048, 2051, 1],
            "Missing frozen dispatch",
        )
    else:
        prior = load(ROOT / plan["inputs"]["guard_receipt"])
        require(
            data["variant"] == "guarded"
            and all(hashes[k] == v for k, v in prior["inputs_sha256"].items())
            and "EvonInfer IQ1 Metal matrix rows=2048" in data["dispatch"]
            and set(data["dispatch"])
            <= {
                "EvonInfer IQ1 Metal matrix rows=2048",
                "EvonInfer IQ1 Metal matrix rows=1024",
            },
            "Changed guarded module, weights or fallback",
        )
    validate_primer(data)
    guarded.environment(data)
    speed = grade_execution(data, receipt)
    grade_capture(data)
    return data, receipt, speed


def compare(paths):
    """Never pool a slow arm with a faster one or infer missing historical text."""
    require(
        1 <= len(paths) <= 3, "One reference and up to two guarded captures"
    )
    historical = load(REFERENCE / "cases.json")
    frozen = original(REFERENCE)
    seen = {historical["startup"]["id"]}
    reports = []
    last_end = None
    for i, path in enumerate(paths):
        data, receipt, speed = read_arm(path, i == 0)
        identity = data["startup"]["id"]
        require(
            identity
            and identity not in seen
            and (
                last_end is None
                or datetime.fromisoformat(receipt["started_at"]) > last_end
            ),
            "Reused or overlapping process",
        )
        seen.add(identity)
        last_end = datetime.fromisoformat(receipt["ended_at"])
        if i == 0:
            control, timing, inputs = data, speed, receipt["inputs_sha256"]
        else:
            require(
                {
                    k
                    for k in inputs.keys() | receipt["inputs_sha256"].keys()
                    if inputs.get(k) != receipt["inputs_sha256"].get(k)
                }
                == {"libggml-metal.so"},
                "Non-Metal input change",
            )
            if i == 1:
                candidate = receipt["inputs_sha256"]
            else:
                require(
                    candidate == receipt["inputs_sha256"],
                    "Changed guarded build",
                )
        prior = trace_comparison(historical, data)
        paired = trace_comparison(control, data)
        expected, actual = wire(control), wire(data)
        paired["content_byte_mismatches"] = [
            k for k, v in expected.items() if actual[k] != v
        ]
        same = not (
            prior["field_mismatches"]
            or prior["stream_mismatches"]
            or any(paired.values())
        )
        cold = {
            k: dict(
                seconds=v["first_s"],
                prefill_s=v["prefill_s"],
                versus_original=v["first_s"] / frozen["cold"][k]["first_s"],
                versus_fresh=v["first_s"] / timing["cold"][k]["first_s"],
            )
            for k, v in speed["cold"].items()
        }
        reports.append(
            dict(
                attempt=path.name,
                variant=data["variant"],
                historical_comparison=prior,
                fresh_comparison=paired,
                captured_outputs_match=same,
                cold=cold,
                within_tolerance=all(
                    max(v["versus_original"], v["versus_fresh"]) <= 1.05
                    for v in cold.values()
                ),
                under_40s=speed["cold_pass"],
                incremental_pass=speed["warm_pass"],
                output_per_s={
                    k: v["output_per_s"] for k, v in speed["warm"].items()
                },
                peak_bytes=speed["peak_bytes"],
            )
        )
    return dict(
        arms=reports,
        capture_complete=len(paths) == 3,
        measured_checks_pass=len(paths) == 3
        and all(
            r["captured_outputs_match"]
            and r["within_tolerance"]
            and r["incremental_pass"]
            for r in reports
        ),
        untrimmed_stream_verified=len(paths) == 3
        and all(r["captured_outputs_match"] for r in reports),
        product_qualified=False,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            compare([Path(p) for p in sys.argv[1:]]), indent=2, allow_nan=False
        )
    )
