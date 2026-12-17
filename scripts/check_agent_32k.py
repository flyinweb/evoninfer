"""Regrade near-window Agent and Code observations, independent of headline metrics."""

import argparse
import json
import math
from pathlib import Path

from agent_32k_cases import (
    KINDS,
    MIN_INPUT,
    RESERVE,
    WINDOW,
    apply,
    fingerprint,
    fixture,
    payload,
)
from perf_journal import load, read_receipt, sha

REFERENCE = [(64, True), (64, False), (96, False), (32, False), (16, False)]


def require(condition, message):
    """Reject partial evidence even when Python assertions are disabled."""
    if not condition:
        raise ValueError(message)


def validate_case(case):
    """Recompute task correctness, context coverage and total API wall time."""
    kind = case["kind"]
    return validate_turns(case, fingerprint(payload(kind, *fixture(kind))))


def validate_turns(case, expected_input):
    """Require a specific request digest before applying the shared three-turn rubric."""
    kind = case["kind"]
    calls = case["calls"]
    require(
        kind in KINDS and case["passed"] is True and "error" not in case,
        f"{kind} failed ({case.get('error', 'missing verdict')})",
    )
    require(
        [c["step"] for c in calls] == ["action", "receipt", "recall"],
        "incomplete turn sequence",
    )
    first, response, follow = calls
    require(
        first["input_sha256"] == expected_input,
        "changed task",
    )
    outcome = apply(kind, first["tool"], first["arguments"])
    require(
        json.loads(response["answer"]) == outcome
        and follow["answer"] == outcome["receipt"],
        "incorrect receipt or recall",
    )
    for call in calls:
        require(
            call["done"] is True
            and call["finish"] == ("tool_calls" if call is first else "stop"),
            "incomplete stream",
        )
        require(
            type(call["prompt"]) is int
            and MIN_INPUT <= call["prompt"] <= WINDOW - RESERVE
            and call["reserve"] == RESERVE,
            "input or output reserve outside 32K band",
        )
        require(
            type(call["output"]) is int
            and 0 < call["output"] <= RESERVE
            and 0 <= call["cached"] <= call["prompt"],
            "invalid token counts",
        )
        require(
            math.isfinite(call["wall_s"])
            and 0 < call["first_visible_s"] <= call["wall_s"],
            "invalid timing",
        )
    wall = sum(c["wall_s"] for c in calls)
    return dict(
        wall_s=wall,
        first_s=first["wall_s"],
        follow_s=wall - first["wall_s"],
        tokens=sum(c["output"] for c in calls),
    )


def validate_arm(arm, host):
    """Require the actual runtime and memory guard to match the declared arm."""
    size = arm["tier"]
    require(
        "error" not in arm and arm["startup"]["status"] == "pass",
        "startup or runtime failure",
    )
    require(
        arm["simulated_ram"] is (host["ram_bytes"] != size << 30)
        and arm["experimental_window"] is (size < 64)
        and arm["startup"]["hardware"] == dict(host, ram_bytes=size << 30),
        "incorrect physical or experimental attribution",
    )
    active = arm["startup"]["active"]
    limit = (size * 3 // 4) << 30
    guard = arm["guard"]
    require(
        active["context"] == WINDOW
        and active["slots"] == 1
        and active["max_tokens"] == RESERVE,
        "wrong live window",
    )
    require(
        active["weights"]
        == {16: "GGUF UD-IQ1_S", 32: "GGUF UD-IQ2_XXS"}.get(size, "MLX Q4")
        and active["dflash"] is (size >= 64 and not arm["control"])
        and (size < 64 or active["adaptive_draft"] is active["dflash"]),
        "wrong weights or draft",
    )
    require(
        guard["blocked"] is False
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == limit,
        "memory guard failed",
    )
    require(
        [c["kind"] for c in arm["cases"]] == list(KINDS), "missing workload"
    )
    return arm["cases"]


def grade_cases(cases, label):
    """Report each completed workload, including siblings of a failed one."""
    issues = []
    for case in cases:
        try:
            row = validate_case(case)
            print(
                f"{label} {case['kind']} · {row['first_s']:.2f} s first · "
                f"{row['follow_s']:.2f} s follow-ups · "
                f"{row['tokens'] / row['wall_s']:.2f} output tok/s including prefill"
            )
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(str(exc))
    require(not issues, ", ".join(issues))


def check(data):
    """Print independent grades. Never average away a failure."""
    require(
        data["schema"] == "evoninfer.agent-code-32k.v1"
        and data["window"] == WINDOW,
        "wrong study",
    )
    host = data["host"]
    require(data["mode"] in ("reference", "physical"), "unknown mode")
    if data["mode"] == "reference":
        require(
            (host["chip"], host["gpu_cores"], host["ram_bytes"])
            == ("Apple M2 Max", 38, 96 << 30),
            "wrong reference host",
        )
        expected = REFERENCE
    else:
        require(
            host["ram_bytes"] in {n << 30 for n in (16, 32, 64, 96)},
            "unsupported capacity",
        )
        expected = [(host["ram_bytes"] >> 30, False)]
    require(
        [(arm["tier"], arm["control"]) for arm in data["arms"]] == expected,
        "missing or reordered profiles",
    )
    failed = []
    for arm in data["arms"]:
        label = str(arm["tier"]) + (
            " control" if arm["control"] else " profile"
        )
        try:
            grade_cases(validate_arm(arm, host), label)
        except (KeyError, TypeError, ValueError) as exc:
            failed.append(f"{label} ({exc})")
    require(not failed, "Unqualified 32K arms: " + ", ".join(failed))


def main():
    """Check the measured ledger against the journal before grading it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Grade a single physical Mac outside the reference gate.",
    )
    args = parser.parse_args()
    attempt = args.path.parent
    data = load(args.path)
    if args.local:
        require(data["mode"] == "physical", "expected one physical Mac")
    else:
        require(
            data["mode"] == "reference",
            "a local run cannot replace the reference sweep",
        )
        require(
            args.path.name == "cases.json", "expected the original case ledger"
        )
        study = attempt.parent.parent
        plan = study / "plan.json"
        status, digest = read_receipt(attempt, load(plan), sha(plan))
        receipt = load(attempt / "receipt.json")
        require(
            status == "complete"
            and digest == sha(args.path)
            and receipt["hardware"] == data["host"]
            and sha(attempt / "receipt.json")
            == load(study / "review.json")["attempts"][attempt.name]
            and load(plan)["workload"] == "agent-code-32k-v1"
            and all(
                receipt["inputs_sha256"][source]
                == sha(Path(__file__).with_name(source))
                for source in ("agent_32k_cases.py", "measure_agent_32k.py")
            ),
            "unbound ledger",
        )
    check(data)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
