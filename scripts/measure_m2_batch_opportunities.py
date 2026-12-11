"""Find concurrently queued short suffixes in the real four-client Agent workload."""

import argparse
import json
import os
import secrets
import tempfile
from collections import Counter
from pathlib import Path

import performance_lint as gate
from desktop_download import digest
from measure_m2_agent import CONTROL, run_seed
from perf_journal import save
from score_agent_trials import pool_trials

from evoninfer import config, hardware, model_files
from evoninfer.store import Store

TOLERANCE_MS = 2


def trace_row(trace, request, ticket, turn, origin):
    """Link the graded request to one service queue span and actual native slot."""
    rid = request["id"]
    if trace["id"] != rid or trace["status"] != 200 or not request["traced"]:
        raise ValueError("A graded request has no successful matching trace")
    (queue,) = (s for s in trace["spans"] if s["phase"] == "queue")
    native = trace["native"]
    if native["new_prefill_tokens"] != request["metrics"]["new_prefill_tokens"]:
        raise ValueError("Trace token count disagrees with the API response")
    offset = trace["time"] - origin
    return dict(
        request_id=rid,
        ticket=ticket,
        turn=turn,
        session_slot=native["session_slot"],
        entered_ms=offset + queue["start_ms"],
        admitted_ms=offset + queue["end_ms"],
        new_rows=native["new_prefill_tokens"],
        prefill_s=native["prefill_seconds"],
        decode_s=native["decode_seconds"],
        native_attempts=native.get("native_attempts", 1),
    )


def opportunity_groups(rows):
    """Each serial admission can head one disjoint group, without extra waiting."""
    ordered = sorted(rows, key=lambda r: (r["admitted_ms"], r["request_id"]))
    if len({r["request_id"] for r in ordered}) != len(rows) or any(
        r["admitted_ms"] < r["entered_ms"]
        or r["prefill_s"] < 0
        or r["decode_s"] < 0
        for r in ordered
    ):
        raise ValueError("Invalid service timeline")
    eligible = [
        r
        for r in ordered
        if 29 <= r["new_rows"] <= 34 and r["native_attempts"] == 1
    ]
    remaining = {r["request_id"] for r in eligible}
    groups = []
    for lead in eligible:
        if lead["request_id"] not in remaining:
            continue
        now = lead["admitted_ms"]
        members = [lead]
        slots = {lead["session_slot"]}
        tickets = {lead["ticket"]}
        for r in eligible:
            if (
                r["request_id"] in remaining
                and r["ticket"] not in tickets
                and r["session_slot"] not in slots
                and r["entered_ms"] <= now - TOLERANCE_MS
                and r["admitted_ms"] >= now + TOLERANCE_MS
            ):
                members.append(r)
                slots.add(r["session_slot"])
                tickets.add(r["ticket"])
                if len(members) == 4:
                    break
        remaining.difference_update(r["request_id"] for r in members)
        total = sum(r["prefill_s"] for r in members)
        groups.append(
            dict(
                requests=[r["request_id"] for r in members],
                widths=[r["new_rows"] for r in members],
                size=len(members),
                ideal_prefill_saved_s=total
                - max(r["prefill_s"] for r in members),
            )
        )
    return groups


def main():
    """Grade all eight frozen seeds and collect existing service traces after timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(CONTROL.read_bytes())
    build = Path(os.environ["EVON_BASE_BUILD"]).resolve()
    bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    inputs = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    if (
        hardware.identity() != base["hardware"]
        or gate.source_digest() != base["source_sha256"]
        or digest(build / "native/bin/nano") != base["native_sha256"]
        or digest(build / "fusion/release/libnano_inferd_core.dylib")
        != base["fusion_sha256"]
        or inputs != base["bundle_files"]
    ):
        raise ValueError(
            "Source, native runtime, Metal archive or hardware changed"
        )
    report = dict(
        hardware=base["hardware"],
        source_sha256=base["source_sha256"],
        native_sha256=base["native_sha256"],
        tolerance_ms=TOLERANCE_MS,
        arms=[],
    )

    def checkpoint():
        save(args.output, report)

    checkpoint()
    for role, label in (("target", "MLX Q4"), ("draft", "DFlash2")):
        for rec in model_files.catalog()[label]["files"]:
            model_files.verify_file(
                config.model_path(role) / rec["path"], rec, lambda: None
            )
    for seed in gate.SEEDS:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            arm = dict(seed=seed, profile="argument-block", outside_cpu={})
            report["arms"].append(arm)
            checkpoint()
            run_seed(
                "argument-block",
                seed,
                home,
                build,
                bundle,
                secrets.token_urlsafe(32),
                arm,
                checkpoint,
                timed_cpu=True,
                record_contended=True,
            )
            frozen = [t for t in base["trials"] if t["seed"] == seed]
            pool_trials([arm["trial"]], {"trials": frozen})
            db = home / "workspace.sqlite3"
            if not db.is_file():
                raise ValueError("Missing private service trace ledger")
            store = Store(db)
            jobs = [
                (case["index"], i, req, store.get("traces", req["id"]))
                for case in arm["trial"]["cases"]
                for i, req in enumerate(case["requests"], 1)
            ]
            origin = min(trace["time"] for _, _, _, trace in jobs)
            arm["timeline"] = [
                trace_row(trace, req, ticket, turn, origin)
                for ticket, turn, req, trace in jobs
            ]
            arm["groups"] = opportunity_groups(arm["timeline"])
            arm["group_sizes"] = dict(Counter(g["size"] for g in arm["groups"]))
            checkpoint()


if __name__ == "__main__":
    main()
