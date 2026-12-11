"""Join four-client Agent tickets to the Qwen worker's prefill clocks and paging."""

import argparse
import json
import math
import os
import secrets
import sys
import tempfile
from functools import partial
from pathlib import Path

import compare_local
import measure_m2_agent as agent
import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from measure_m2_shard_layout import verify_models
from perf_journal import save
from profile_m2_tool_decode import token_hash
from score_agent_trials import pool_trials

from evoninfer import config, hardware, memory, telemetry
from evoninfer.store import Store

SEEDS = (1217, 28301, 28301, 1217)
FIELDS = (
    "prefill_started",
    "prefill_seconds",
    "prefill_gpu_seconds",
    "prefill_usage_before",
    "prefill_usage_after",
    "prefill_forwards",
    "decode_started",
    "decode_seconds",
    "cache_before",
    "cache_after",
    "prefill_tokens",
    "static_prefix_reused",
    "wide_cold_calls",
    "sampled_q4_groups",
    "qwen4_m2max_archive_hits",
    "qwen4_m2max_archive_misses",
    "qwen4_m2max_embedded",
)


def instrument():
    """Log every native exchange in the private service, including the untimed warmup."""
    from experiments import verified_argument

    from evoninfer.engine.backend import LoggedSession

    verified_argument.install()
    original = LoggedSession.request
    path = Path(os.environ["EVONINFER_HOME"]) / "prefill-frames.jsonl"

    def request(self, payload, *, on_token=None):
        active = telemetry.ACTIVE.get()
        tokens = payload.get("tokens", [])
        row = dict(
            request_id=active.data["id"] if active else None,
            http_started=active.start if active else None,
            native_id=payload["id"],
            slot=payload.get("slot"),
            reset=bool(payload.get("reset")),
            input_tokens=len(tokens),
            input_sha256=token_hash(tokens),
            max_tokens=payload["max_tokens"],
            worker_pid=self.process.pid,
            sent=telemetry.clock(),
        )
        try:
            result = original(self, payload, on_token=on_token)
            row["received"] = telemetry.clock()
            row.update({key: result[key] for key in FIELDS})
            for key in ("prefill_extended_submits", "decode_extended_submits"):
                if key in result:
                    row[key] = result[key]
            row.update(
                output_tokens=len(result["tokens"]),
                output_sha256=token_hash(result["tokens"]),
            )
            return result
        except Exception as error:
            row["error"] = type(error).__name__
            raise
        finally:
            row["pressure"] = memory.pressure()
            with path.open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)

    LoggedSession.request = request


def server(command, env, log):
    """Apply the chosen native setting to the otherwise fixed instrumented service."""
    if command[2] != "--serve" or command[3] not in (
        "service-prefix",
        "service-wide",
        "service-early-submit",
    ):
        raise ValueError("Unexpected serving profile for prefix tracing")
    clean = {k: v for k, v in env.items() if not k.startswith("EVON_M2_")}
    clean.update(
        EVON_M2_WIDE_COLD="1" if command[3] == "service-wide" else "0",
        EVON_M2_EARLY_SUBMIT="1"
        if command[3] == "service-early-submit"
        else "0",
        EVON_M2_SHARD_LAYOUT="0",
        EVON_M2_EIGHT_PATH="vector",
        EVON_M2_BOUNDED_SHORT="1",
    )
    return compare_local.server(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--serve",
            *command[4:],
            "--context",
            "16384",
        ],
        clean,
        log,
    )


def bind(arm, frozen):
    """Regrade the cohort and require a complete chain from every call to native frames."""
    trial = arm["trial"]
    source = {
        "trials": [t for t in frozen["trials"] if t["seed"] == arm["seed"]]
    }
    pool_trials([trial], source)
    frames = arm["frames"]
    traces = {t["id"]: t for t in arm["traces"]}
    calls = {
        r["id"]: (case["index"], turn)
        for case in trial["cases"]
        for turn, r in enumerate(case["requests"], 1)
        if r.get("traced")
    }
    if (
        len(calls) != 2 * trial["jobs"]
        or set(calls) != set(traces)
        or set(calls) != {r["request_id"] for r in frames if r["request_id"]}
        or len({r["worker_pid"] for r in frames}) != 1
        or not any(r["request_id"] is None for r in frames)
    ):
        raise ValueError(
            "Missing or duplicate measured requests, warmup, worker or traces"
        )
    totals = {}
    for frame in frames:
        if "error" in frame:
            raise ValueError("A native exchange failed")
        before, after = (
            frame["prefill_usage_before"],
            frame["prefill_usage_after"],
        )
        if (
            before is None
            and after is None
            and not frame["input_tokens"]
            and not frame["max_tokens"]
        ):
            continue  # Save-only cartridge frames have no prefill interval.
        if (
            not before
            or not after
            or any(
                type(frame[k]) not in (float, int)
                or not math.isfinite(frame[k])
                or frame[k] < 0
                for k in (
                    "prefill_seconds",
                    "prefill_gpu_seconds",
                    "decode_seconds",
                    "prefill_started",
                )
            )
            or (
                frame["prefill_forwards"]
                and (
                    not frame["qwen4_m2max_embedded"]
                    or not frame["qwen4_m2max_archive_hits"]
                    or frame["qwen4_m2max_archive_misses"]
                )
            )
        ):
            raise ValueError(
                "Missing native clocks, resource counts or strict Metal archive"
            )
        for name in ("pageins", "disk_read_bytes"):
            if not 0 <= before[name] <= after[name]:
                raise ValueError(
                    "Native cumulative paging counters moved backwards"
                )
        rid = frame["request_id"]
        if rid is None:
            continue
        case, turn = calls[rid]
        work = totals.setdefault(
            rid,
            dict(
                request_id=rid,
                case=case,
                turn=turn,
                first_native=frame["sent"],
                frames=0,
                prefill_s=0.0,
                gpu_s=0.0,
                decode_s=0.0,
                pageins=0,
                read_bytes=0,
                queue_s=traces[rid]["queue_ms"] / 1000,
                http_s=traces[rid]["total_ms"] / 1000,
            ),
        )
        work["frames"] += 1
        work["first_native"] = min(work["first_native"], frame["sent"])
        for out, key in (
            ("prefill_s", "prefill_seconds"),
            ("gpu_s", "prefill_gpu_seconds"),
            ("decode_s", "decode_seconds"),
        ):
            work[out] += frame[key]
        work["pageins"] += after["pageins"] - before["pageins"]
        work["read_bytes"] += (
            after["disk_read_bytes"] - before["disk_read_bytes"]
        )
    if set(totals) != set(calls):
        raise ValueError("A measured request has no ordinary prefill exchange")
    ordered = sorted(totals.values(), key=lambda r: r["first_native"])
    first = ordered[0]
    tail = max(trial["cases"], key=lambda case: case["wall_s"])
    share = first["prefill_s"] / sum(r["prefill_s"] for r in ordered)
    return dict(
        requests=ordered,
        first_prefill_share=share,
        first_disk_signature=share >= 0.5
        and first["read_bytes"] >= 128 * 2**20,
        tail_ticket=tail["index"],
        tail_s=tail["wall_s"],
        tail_request_ids=[r["id"] for r in tail["requests"]],
    )


def run_traced_arm(arm, build, base, checkpoint):
    """Keep native frames and traces from a fresh service even if a run fails."""
    with tempfile.TemporaryDirectory() as temp:
        home = Path(temp)
        try:
            agent.run_seed(
                arm["profile"],
                arm["seed"],
                home,
                build,
                build / "bundle",
                secrets.token_urlsafe(32),
                arm,
                checkpoint,
                timed_cpu=True,
                record_contended=True,
            )
        finally:
            logfile = home / "prefill-frames.jsonl"
            arm["frames"] = (
                [json.loads(line) for line in logfile.read_text().splitlines()]
                if logfile.exists()
                else []
            )
            db = home / "workspace.sqlite3"
            arm["traces"] = Store(db).rows("traces") if db.exists() else []
            checkpoint()
    arm["timing"] = bind(arm, base)


def main():
    """Run two independent workers per seed with the existing four-client grader."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compare-tiles", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, receipt = reviewed(args.source)
    base = json.loads(agent.CONTROL.read_bytes())
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    bundle = build / "bundle"
    host = hardware.identity()
    worker = digest(build / "native/bin/nano")
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        host != source["hardware"]
        or host != base["hardware"]
        or worker != source["worker_sha256"]
        or files != source["bundle_files"]
        or fusion != receipt["inputs_sha256"]["fusion"]
    ):
        raise ValueError(
            "Reference worker, archive, fusion or hardware differs"
        )
    report = dict(
        hardware=host,
        worker_sha256=worker,
        bundle_files=files,
        fusion_sha256=fusion,
        source_sha256=gate.source_digest(),
        reference_sha256=digest(args.source),
        protocol=gate.PROTOCOL,
        timing_mode="diagnostic",
        arms=[],
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    verify_models(config.model_path("target"), config.model_path("draft"))
    agent.server = server
    schedule = [(seed, "service-prefix") for seed in SEEDS]
    if args.compare_tiles:
        schedule = [
            (seed, profile)
            for i, seed in enumerate(SEEDS)
            for profile in (
                ("service-prefix", "service-wide")
                if i in (0, 2)
                else ("service-wide", "service-prefix")
            )
        ]
    for seed, profile in schedule:
        arm = dict(
            seed=seed,
            profile=profile,
            outside_cpu={},
            warmup_passed=None,
        )
        report["arms"].append(arm)
        checkpoint()
        run_traced_arm(arm, build, base, checkpoint)
        timed = [f for f in arm["frames"] if f["request_id"]]
        arm["wide_calls"] = sum(f["wide_cold_calls"] for f in timed)
        if (arm["wide_calls"] > 0) != (profile == "service-wide"):
            raise ValueError(
                "The measured frames did not use the selected tile"
            )
        checkpoint()
    if args.compare_tiles:
        pairs = []
        for i in range(0, len(schedule), 2):
            control, wide = sorted(
                report["arms"][i : i + 2], key=lambda arm: arm["profile"]
            )
            gain = (
                wide["trial"]["correct_per_minute"]
                / control["trial"]["correct_per_minute"]
                - 1
            )
            reduction = (
                1
                - wide["timing"]["requests"][0]["gpu_s"]
                / control["timing"]["requests"][0]["gpu_s"]
            )
            clean = all(
                a["warmup_passed"]
                and a["trial"]["passed"] == 8
                and not a["outside_cpu"]["contended"]
                and all(f["pressure"] == 1 for f in a["frames"])
                for a in (control, wide)
            )
            pairs.append(
                dict(
                    seed=wide["seed"],
                    goodput_gain=gain,
                    first_gpu_reduction=reduction,
                    qualifies=clean
                    and gain >= 0.05
                    and reduction >= 0.05
                    and wide["trial"]["p95_job_s"]
                    <= control["trial"]["p95_job_s"],
                )
            )
        report["pairs"] = pairs
        report["advance_to_full_crossover"] = all(p["qualifies"] for p in pairs)
        checkpoint()
        return
    report["first_disk_signature_repeated"] = all(
        a["warmup_passed"]
        and a["trial"]["passed"] == 8
        and not a["outside_cpu"]["contended"]
        and all(f["pressure"] == 1 for f in a["frames"])
        and a["timing"]["first_disk_signature"]
        for a in report["arms"]
    )
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        from evoninfer.cli import main as cli

        instrument()
        raise SystemExit(cli(sys.argv[2:]))
    main()
