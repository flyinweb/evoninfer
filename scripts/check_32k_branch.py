"""Regrade a paired 32K checkpoint run before interpreting the prefill delta."""

import argparse
import math
from pathlib import Path

from agent_32k_cases import KINDS, fingerprint, payload
from check_agent_32k import require, validate_turns
from measure_32k_branch import KEY, branch_fixture
from perf_journal import load, read_receipt, sha

JOBS = [(k, p) for k in KINDS for p in ("initial", "edited")] + [
    ("code", "isolated")
]


def grade_arm(arm):
    """Verify the five jobs and their original workspace identities in one arm."""
    active = arm["startup"]["active"]
    guard = arm["guard"]
    require(
        "error" not in arm
        and arm["verified_process"] is True
        and arm["tier"] == 16
        and arm["simulated_ram"] is True
        and arm["experimental_window"] is True
        and arm["startup"]["status"] == "pass"
        and arm["startup"]["hardware"]["ram_bytes"] == 16 << 30
        and active["context"] == 32768
        and active["slots"] == 1
        and active["max_tokens"] == 4096
        and active["weights"] == "GGUF UD-IQ1_S"
        and active["prompt_microbatch"] == 512
        and active["compact_prefill"] is True
        and active["ple_cache_mib"] == 64
        and active["joined_tail"] is True
        and active["persistent_prefix"] is True
        and active["recirculation"] is False
        and active["kernel"] == "llama.cpp b13104 · Metal"
        and active["dflash"] is False
        and guard["blocked"] is False
        and 0
        < guard["peak_bytes"]
        < guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Incorrect boot, worker or memory guard",
    )
    require(
        [(c["kind"], c["phase"]) for c in arm["cases"]] == JOBS,
        "Missing job or isolation probe",
    )
    wall = 0.0
    edits = []
    for case in arm["cases"]:
        kind, phase = case["kind"], case["phase"]
        key = "independent-workspace" if phase == "isolated" else KEY
        body = payload(kind, *branch_fixture(kind, phase != "initial"))
        body["prompt_cache_key"] = key
        grade = validate_turns(case, fingerprint(body))
        first = case["calls"][0]
        if phase != "isolated":
            wall += grade["wall_s"]
        if phase == "edited":
            edits.append((first["prefill_s"], first["cached"]))
        else:
            require(
                first["cached"] == 0,
                "Unexpected reuse on initial or isolated prompt",
            )
        require(
            math.isfinite(first["prefill_s"])
            and 0 < first["prefill_s"] <= first["wall_s"],
            "Invalid prefill time",
        )
    return wall, edits


def compare(data):
    """Require individually improved edits, aggregate savings and lower API time."""
    host = data["host"]
    require(
        data["schema"] == "evoninfer.32k-branch.v1"
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and [a["states"] for a in data["arms"]] == [2, 4],
        "Wrong host or comparison",
    )
    (base, old), (candidate, new) = map(grade_arm, data["arms"])
    before = sum(t for t, _ in old)
    after = sum(t for t, _ in new)
    require(
        all(
            time < ref and cached > 24000
            for (time, cached), (ref, _) in zip(new, old, strict=True)
        )
        and after <= 0.8 * before
        and candidate < base,
        "No qualifying improvement",
    )
    return dict(
        edited_prefill_s=[before, after], four_job_api_s=[base, candidate]
    )


def main():
    """Accept only the original complete journal artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    attempt = parser.parse_args().attempt.resolve()
    plan = attempt.parent.parent / "plan.json"
    config = load(plan)
    status, digest = read_receipt(attempt, config, sha(plan))
    path = attempt / "cases.json"
    data = load(path)
    receipt = load(attempt / "receipt.json")
    if status == "complete" and receipt.get("untracked_source_sha256"):
        raise ValueError(
            "Diagnostic only: untracked source at measurement time"
        )
    require(
        config["workload"] == "qwen-32k-branch-v1"
        and status == "complete"
        and digest == sha(path)
        and receipt["hardware"] == data["host"]
        and receipt["inputs_sha256"]["driver"]
        == sha(Path(__file__).with_name("measure_32k_branch.py"))
        and receipt["inputs_sha256"]["measure_agent_32k.py"]
        == sha(Path(__file__).with_name("measure_agent_32k.py"))
        and receipt["inputs_sha256"]["agent_32k_cases.py"]
        == sha(Path(__file__).with_name("agent_32k_cases.py")),
        "Unbound 32K branch observation",
    )
    print(compare(data))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
