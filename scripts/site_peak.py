"""Compare complete single-client runs on the reference Mac using the same two seeds."""

import hashlib
import json
import math
import re
from datetime import datetime, timezone

SOURCE = "https://github.com/flyinweb/evoninfer/blob/ceeb7bb6f7e6a7f4b441e64b63eb42d9544b59eb/docs/evidence/qwen4-m2max.json"
ARCHIVE_SHA256 = (
    "505f69e219a01fd86125cc860d206cd5a91c73c09758dbf95818130f92431f52"
)
SEEDS = (2609, 2610)
CHECKS = {"tool_and_arguments", "final_answer", "status_words", "receipt"}
PRE_TRACE_RELEASE = (
    "91455aadd302470b017e357906cf4c0e2b29730165ea31d48b57b07701576575"
)


def check_turns(case):
    """Check new release ledgers preserve each attempted call, including failures."""
    turns = case.get("turns", [])
    phases = [turn["phase"] for turn in turns]
    valid = ["tool_selection", "final_answer"]
    if phases != valid and not (phases == valid[:1] and not case["passed"]):
        raise ValueError("Missing recurrent per-turn evidence")
    for i, turn in enumerate(turns):
        response = turn["response_sha256"]
        if (
            not re.fullmatch("[0-9a-f]{64}", turn["history_sha256"])
            or (response is None and (case["passed"] or i != len(turns) - 1))
            or (
                response is not None
                and not re.fullmatch("[0-9a-f]{64}", response)
            )
            or type(turn["completion_tokens"]) is not int
            or turn["completion_tokens"] < 0
        ):
            raise ValueError(
                "Invalid recurrent turn fingerprints or token counts"
            )
    if (
        sum(turn["completion_tokens"] for turn in turns)
        != case["output_tokens"]
    ):
        raise ValueError("Recurrent turn tokens disagree with the ticket total")


def cohort(trials, name, date, source, runbook, packaged=False):
    """Score all 32 requests. Keep one-seed rates separate from the headline."""
    if sorted(t["seed"] for t in trials) != list(SEEDS):
        raise ValueError(
            "The peak comparison needs both original recurrent seeds"
        )
    runs = []
    for t in trials:
        if packaged and (
            t["concurrency"],
            t["requested_jobs"],
            t["reasoning"],
            t["user_hint_width"],
            t["completed_turns_before_hint"],
            t["first_tool_verify_cap"],
            t["response_contract"],
            t["same_tenant_across_seeds"],
            t["moe_mode"],
        ) != (1, 16, "low", 32, 1, 0, "two-labels", False, None):
            raise ValueError(
                "Recurrent prompt or verification settings changed"
            )
        if t["runbook_sha256"] != runbook or t.get("requested", 16) != 16:
            raise ValueError("Recurrent runbook or ticket count changed")
        cases = t["cases"]
        if len(cases) != 16:
            raise ValueError("Invalid recurrent trial length")
        for index, case in enumerate(cases, start=1):
            checks = case.get("checks", {})
            if (
                case["ticket"] != f"CI-{t['seed']:04d}-{index:02d}"
                or type(case["passed"]) is not bool
            ):
                raise ValueError("Wrong recurrent ticket or verdict")
            if checks and (
                set(checks) != CHECKS
                or any(type(v) is not bool for v in checks.values())
            ):
                raise ValueError("Incomplete recurrent correctness checks")
            if case["passed"] != (bool(checks) and all(checks.values())):
                raise ValueError(
                    "A recurrent verdict differs from the tool, status or receipt grade"
                )
        passed = sum(c["passed"] for c in cases)
        wall = t["elapsed_s"] if packaged else t["wall_s"]
        tokens = t["output_tokens"]
        if (
            passed != t["passed"]
            or not math.isfinite(wall)
            or wall <= 0
            or not 0 < t["decode_s"] <= wall
            or tokens != sum(c["output_tokens"] for c in cases)
        ):
            raise ValueError(
                "Recurrent grades, token accounting or timing disagree"
            )
        runs.append(
            {
                "seed": t["seed"],
                "passed": passed,
                "wall": wall,
                "decode": t["decode_s"],
                "tokens": tokens,
                "rate": 60 * passed / wall,
            }
        )
    passed = sum(r["passed"] for r in runs)
    wall = sum(r["wall"] for r in runs)
    tokens = sum(r["tokens"] for r in runs)
    return dict(
        name=name,
        date=date,
        source=source,
        runs=runs,
        passed=passed,
        wall=wall,
        rate=60 * passed / wall,
        decode=tokens / sum(r["decode"] for r in runs),
        e2e=tokens / wall,
        tokens=tokens,
    )


def peak_values(root, public, current):
    """Select the best measured fully correct cohort and preserve each release score."""
    runbook = hashlib.sha256(
        (root / "scripts/fixtures/recurrent-runbook.txt").read_bytes()
    ).hexdigest()
    archive = (root / "docs/evidence/qwen4-m2max.json").read_bytes()
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(
            "The historical record differs from its linked immutable source"
        )
    historic = json.loads(archive)
    hw = historic["hardware"]
    protocol = historic["protocol"]
    if (
        hw["chip"],
        hw["gpu_cores"],
        hw["unified_memory_gib"],
        protocol["recurrent_reasoning"],
        protocol["recurrent_hint_width"],
        protocol["recurrent_tickets_per_seed"],
    ) != ("Apple M2 Max", 38, 96, "low", 32, 16):
        raise ValueError(
            "Historical comparison requires the reference hardware and workload"
        )
    profiles = {
        "default": "Tuned default",
        "buffered": "Fixed shapes",
        "embedded": "Embedded draft weights",
    }
    records = []
    for mode, name in profiles.items():
        trials = [
            t["single"]
            for t in historic["initial_trials"]
            if t["mode"] == mode and t["warmup_passed"] == 1
        ]
        row = cohort(trials, name, historic["date"], SOURCE, runbook)
        row["experiment"] = (mode, "docs/evidence/qwen4-m2max.json")
        records.append(row)

    current_run = None
    for path in sorted((public / "benchmarks/recurrent").glob("v*.json")):
        raw = path.read_bytes()
        r = json.loads(raw)
        if hashlib.sha256(raw).hexdigest() != PRE_TRACE_RELEASE:
            for trial in r["trials"]:
                for case in trial["cases"]:
                    check_turns(case)
        shipping = json.loads((public / "benchmarks" / path.name).read_text())
        if (
            r["tag"] != path.stem
            or r["protocol"] != "recurrent-single-v1"
            or r.get("schema") != 1
            or any(
                r[k] != shipping[k]
                for k in (
                    "tag",
                    "source",
                    "image",
                    "bytes",
                    "sha256",
                    "worker_sha256",
                    "hardware",
                    "revisions",
                )
            )
        ):
            raise ValueError(
                "Recurrent score has no matching measured Mac installer"
            )
        started, end = (
            datetime.fromisoformat(r[k]) for k in ("started_at", "completed_at")
        )
        if (
            started.tzinfo is None
            or end.tzinfo is None
            or not started < end <= datetime.now(timezone.utc)
        ):
            raise ValueError("Invalid recurrent run timestamps")
        name = "EvonWork " + r["tag"][1:].replace("-preview.", " Preview ")
        source = "/benchmarks/recurrent/" + path.name
        row = cohort(
            r["trials"],
            name,
            end.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            source,
            runbook,
            True,
        )
        if row["wall"] > (end - started).total_seconds() + 1:
            raise ValueError(
                "Recurrent wall time exceeds the measurement window"
            )
        row["experiment"] = (r["tag"], "website/public" + source)
        records.append(row)
        if r["tag"] == current["tag"]:
            current_run = row
    if current_run is None:
        raise ValueError(
            "Measure this signed installer on both recurrent seeds before publishing"
        )
    eligible = [r for r in records if r["passed"] == 32]
    if not eligible:
        raise ValueError("No fully correct 32-ticket reference-Mac peak")
    best = max(eligible, key=lambda r: (r["rate"], r["date"]))
    fastest, owner = max(
        ((seed, r) for r in eligible for seed in r["runs"]),
        key=lambda pair: pair[0]["rate"],
    )
    return {
        "peak_rate": f"{best['rate']:.2f}",
        "peak_experiment": best["experiment"],
        "peak_profile": best["name"],
        "peak_kind": "Benchmark build"
        if best["source"] == SOURCE
        else "Signed installer",
        "peak_e2e": f"{best['e2e']:.2f}",
        "peak_date": best["date"],
        "peak_passed": best["passed"],
        "peak_total": 32,
        "peak_wall": f"{best['wall']:.2f}",
        "peak_tokens": f"{best['tokens']:,}",
        "peak_source": best["source"],
        "peak_decode": f"{best['decode']:.2f}",
        "release_single_rate": f"{current_run['rate']:.2f}",
        "release_single_date": current_run["date"],
        "release_single_source": current_run["source"],
        "release_single_wall": f"{current_run['wall']:.2f}",
        "release_single_tokens": f"{current_run['tokens']:,}",
        "release_single_decode": f"{current_run['decode']:.2f}",
        "release_single_passed": current_run["passed"],
        "release_single_e2e": f"{current_run['e2e']:.2f}",
        "peak_seed_rate": f"{fastest['rate']:.2f}",
        "peak_seed": fastest["seed"],
        "peak_seed_profile": owner["name"],
        "peak_seed_source": owner["source"],
        "recurrent_axis": int(math.ceil(max(r["rate"] for r in records))),
    }
