"""Require an identical graded tool action across a long native prefix restore."""

from pathlib import Path

from agent_32k_cases import apply, fingerprint, fixture, payload
from check_agent_32k import require, validate_case
from perf_journal import load, read_receipt, sha

ROOT = Path(__file__).resolve().parents[1]
STYLES = [
    "original",
    "boundary",
    "label",
    "quote",
    "format",
    "labeled-format",
    "reference",
]


def check(data):
    """Grade the common first action before interpreting distinct result renderers."""
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["schema"] == "evoninfer.tool-grounding.v1"
        and "error" not in data
        and data["host"]["ram_bytes"] == 96 << 30
        and data["host"]["gpu_cores"] == 38
        and data["host"]["chip"] == "Apple M2 Max"
        and data["tier"] == 96
        and data["target_only"] is False
        and data["startup"]["status"] == "pass"
        and active["dflash"] is True
        and active["weights"] == "MLX Q4"
        and active["slots"] == 1
        and active["context"] == 32768
        and active["max_tokens"] == 4096
        and guard["blocked"] is False
        and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 72 << 30,
        "Expected the native 96 GiB single-slot Q4 profile",
    )
    require(
        [c["style"] for c in data["cases"]] == STYLES, "Missing tool styles"
    )
    expected = fingerprint(payload("agent", *fixture("agent")))
    successes = []
    for index, case in enumerate(data["cases"]):
        first = case["calls"][0]
        require(
            case["kind"] == "agent"
            and first["step"] == "action"
            and first["input_sha256"] == expected
            and first["prompt"] == 27703
            and first["reserve"] == 4096
            and first["cached"] == (26624 if index else 0)
            and first["done"] is True
            and first["finish"] == "tool_calls",
            "Changed input, invalid restore or missing action",
        )
        apply("agent", first["tool"], first["arguments"])
        if case["passed"]:
            validate_case(case)
            successes.append(case["style"])
    return successes


def main():
    """Bind the regression to its renderer, frozen driver and reviewed run."""
    root = ROOT / "docs/performance/experiments/qwen-32k-restore"
    attempt = root / "attempts/20261217T163933Z-0eed3698"
    plan = load(root / "plan.json")
    receipt = load(attempt / "receipt.json")
    status, digest = read_receipt(attempt, plan, sha(root / "plan.json"))
    data = load(attempt / "cases.json")
    require(
        status == "complete"
        and digest == sha(attempt / "cases.json")
        and load(root / "review.json")["attempts"][attempt.name]
        == sha(attempt / "receipt.json")
        and data["host"] == receipt["hardware"]
        and all(
            receipt["inputs_sha256"][key] == sha(ROOT / value)
            for key, value in plan["inputs"].items()
            if key == "restore" or value.startswith("scripts/")
        ),
        "Unbound prefix regression",
    )
    passed = check(data)
    print(
        "7/7 first actions match after zero or 26,624 reused tokens. Complete tasks:",
        ", ".join(passed),
    )


if __name__ == "__main__":
    main()
