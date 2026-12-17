"""Require cold Q4 tasks and all eight long restores in one reviewed sweep."""

from pathlib import Path

from agent_32k_cases import WINDOW
from check_agent_32k import REFERENCE, require, validate_arm, validate_case
from perf_journal import load, read_receipt, sha

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/qwen-32k-replay"
ATTEMPT = STUDY / "attempts/20261217T170901Z-2c77713f"


def reviewed():
    """Bind the matrix to its review, hardware, executable driver and grader."""
    plan = load(STUDY / "plan.json")
    status, digest = read_receipt(ATTEMPT, plan, sha(STUDY / "plan.json"))
    receipt = load(ATTEMPT / "receipt.json")
    data = load(ATTEMPT / "cases.json")
    require(
        status == "complete"
        and digest == sha(ATTEMPT / "cases.json")
        and load(STUDY / "review.json")["attempts"][ATTEMPT.name]
        == sha(ATTEMPT / "receipt.json")
        and data["host"] == receipt["hardware"]
        and plan["workload"] == "agent-code-32k-v1"
        and all(
            receipt["inputs_sha256"][key] == sha(ROOT / path)
            for key, path in plan["inputs"].items()
            if path.startswith("scripts/") or key in ("restore", "backend")
        ),
        "Unbound Q4 replay evidence",
    )
    return data


def check(data):
    """A warm response cannot replace a failed cold task, or vice versa."""
    host = data["host"]
    require(
        data["schema"] == "evoninfer.agent-code-32k.v1"
        and data["mode"] == "reference"
        and data["window"] == WINDOW
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and [(a["tier"], a["control"]) for a in data["arms"]] == REFERENCE,
        "Expected the original five-arm reference matrix",
    )
    for arm in data["arms"]:
        for case in validate_arm(arm, host):
            first = case["calls"][0]
            require(first["cached"] == 0, "Expected a cold first prompt")
            draft = arm["tier"] >= 64 and not arm["control"]
            replays = case.get("replays", [])
            require(len(replays) == (2 if draft else 0), "Wrong replay count")
            if arm["tier"] < 64:
                # The independent five-arm gate grades both GGUF tasks.
                continue
            validate_case(case)
            for replay in replays:
                require(replay["kind"] == case["kind"], "Wrong replay task")
                validate_case(replay)
                action = replay["calls"][0]
                require(
                    action["cached"] >= 24000
                    and action["prompt"] == first["prompt"],
                    "Expected the same long prompt and a verified restore",
                )


if __name__ == "__main__":
    try:
        check(reviewed())
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        raise SystemExit(str(exc)) from exc
    print(
        "Q4 only · 6/6 cold tasks and 8/8 warm tasks passed. See perf-32k-lint for GGUF."
    )
