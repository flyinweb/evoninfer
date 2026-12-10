"""Compare Mac runtime configurations on the website's four fixed CI seeds."""

import hashlib
import json
import re
from datetime import date, datetime, timezone

from score_agent_trials import pool_trials


def source_url(entry):
    """Require immutable evidence from the project's public GitHub repository."""
    match = re.fullmatch(
        r"https://github\.com/flyinweb/evoninfer/blob/([0-9a-f]{40})/(docs/evidence/[\w-]+\.json)",
        entry["source"],
    )
    if not match:
        raise ValueError(
            "Use a commit-pinned public case record for the comparison"
        )
    return f"https://raw.githubusercontent.com/flyinweb/evoninfer/{match[1]}/{match[2]}"


def measured_profiles(docs, catalog, peers, hardware, reference):
    """Read registered timing runs and require matching inputs and execution settings."""
    if {p.name for p in docs.glob("m2max-candidate-*-timing.json")} != {
        entry["file"] for entry in catalog
    }:
        raise ValueError(
            "Register every measured M2 Max timing report before publishing"
        )
    workload = peers["workload"]
    stock = peers["arms"]["nano77cache"]
    profiles = []
    for entry in catalog:
        source_url(entry)
        recorded = datetime.fromisoformat(entry["recorded_at"])
        if (
            recorded.tzinfo is None
            or recorded > datetime.now(timezone.utc)
            or recorded.date() < date.fromisoformat(entry["measured_on"])
        ):
            raise ValueError(
                "Invalid reference-Mac measurement or publication date"
            )
        raw = (docs / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(
                "The paired runtime evidence differs from its published source"
            )
        run = json.loads(raw)
        protocol = run["protocol"]
        if (
            any(
                run["hardware"][k] != hardware[k]
                for k in ("chip", "arch", "ram_bytes", "gpu_cores")
            )
            or run["profile"] != entry["profile"]
            or run["stock_sha256"] != stock["native_sha256"]
            or protocol["stock"] != stock["revision"]
            or protocol["stock_cache"]
            != "fresh cartridges, 12 GiB, 256-token minimum"
            or any(
                protocol[k] != workload[w]
                for k, w in (
                    ("target", "target_revision"),
                    ("draft", "draft_revision"),
                    ("clients", "clients"),
                    ("jobs", "jobs_per_seed"),
                    ("context", "per_conversation_context_limit"),
                    ("reference_lines", "reference_lines"),
                    ("output_cap", "output_cap_per_turn"),
                    ("temperature", "temperature"),
                    ("reasoning", "reasoning"),
                )
            )
        ):
            raise ValueError(
                "The timing run uses different hardware, weights or CI settings"
            )
        matched = [
            trial
            for trial in run["trials"]
            if trial["seed"] in workload["seeds"]
        ]
        if any(
            t["stock_reused"]
            or t["seed"] != t["stock"]["seed"]
            or t["seed"] != t["fused"]["seed"]
            for t in matched
        ):
            raise ValueError(
                "Both runtimes must run the same four seeds in the paired experiment"
            )
        profiles.append(
            (
                entry,
                pool_trials([t["fused"] for t in matched], reference),
                pool_trials([t["stock"] for t in matched], reference),
            )
        )
    return profiles


def comparison_values(profiles, installers):
    """Prefer the highest fully correct Evon run, and use the latest paired stock control."""
    options = [
        (
            pool,
            entry["measured_on"],
            entry["label"] + " · benchmark build",
            entry["source"],
        )
        for entry, pool, _ in profiles
    ]
    options.extend(installers)
    correct = [r for r in options if r[0]["passed"] == r[0]["requested"]]
    if not correct:
        raise ValueError("No complete, fully correct four-client reference run")
    # If published precision ties, prefer the more recent measurement.
    best, day, profile, source = max(
        correct, key=lambda r: (round(r[0]["correct_per_minute"], 2), r[1])
    )
    entry, _, stock = max(
        profiles, key=lambda r: datetime.fromisoformat(r[0]["recorded_at"])
    )
    return {
        "comparison_rate": f"{best['correct_per_minute']:.2f}",
        "comparison_passed": best["passed"],
        "comparison_p95": f"{best['p95_job_s']:.2f}",
        "comparison_wall": f"{best['wall_s']:.2f}",
        "comparison_profile": profile,
        "comparison_source": source,
        "comparison_date": day,
        "nano77cache_rate": f"{stock['correct_per_minute']:.2f}",
        "nano77cache_passed": stock["passed"],
        "nano77cache_p95": f"{stock['p95_job_s']:.2f}",
        "nano77cache_source": entry["source"],
        "nano77cache_date": entry["measured_on"],
    }
