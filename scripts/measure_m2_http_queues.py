"""Compare four live HTTP clients on one serial or four private native queues."""

import argparse
import json
import os
import secrets
import sys
import tempfile
import threading
from functools import partial
from pathlib import Path

import compare_local
import measure_m2_agent as agent
import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from experiments import verified_argument
from experiments.host_load import wait_idle
from measure_m2_shard_layout import verify_models
from perf_journal import save
from profile_m2_tool_decode import token_hash
from public_diagnostics import public_native_diagnostic
from score_agent_trials import pool_trials

from evoninfer import config, hardware, memory, telemetry
from evoninfer.engine.backend import LoggedSession
from evoninfer.store import Store

CONTROL = "serial-http"
CANDIDATE = "private-http"
OWNER_WARM = "owner-warm-http"
STUDY = gate.ROOT / "docs/performance/experiments/m2max-private-http-queues"
SEQUENCE = (
    (1217, CONTROL),
    (1217, CANDIDATE),
    (28301, CANDIDATE),
    (28301, CONTROL),
)
FIELDS = (
    "http_queue_lane",
    "prefill_started",
    "prefill_seconds",
    "prefill_forwards",
    "decode_started",
    "decode_seconds",
    "static_prefix_reused",
    "prefill_tokens",
    "cache_before",
    "cache_after",
    "prefix_budget_skips",
    "prefix_storage_bytes",
    "metal_allocated_bytes",
    "qwen4_m2max_archive_hits",
    "qwen4_m2max_archive_misses",
    "qwen4_m2max_embedded",
    "speculative_batches",
    "verify_rounds",
    "verify_trace_dropped",
)


def instrument(policy=verified_argument.install, extra_fields=()):
    """Capture request-scoped results at the same JSONL boundary in both arms."""
    policy()
    fields = FIELDS + tuple(extra_fields)
    original = LoggedSession.request
    target = Path(os.environ["EVONINFER_HOME"]) / "native-frames.jsonl"
    writer = threading.Lock()

    def request(self, payload, *, on_token=None):
        active = telemetry.ACTIVE.get()
        frame = dict(
            request_id=active.data["id"] if active else None,
            worker_pid=self.process.pid,
            slot=payload.get("slot"),
            native_id=payload["id"],
            sent=telemetry.clock(),
            input_tokens=len(payload["tokens"]),
            input_sha256=token_hash(payload["tokens"]),
            max_tokens=payload["max_tokens"],
            reset=bool(payload.get("reset")),
            static_prefix=payload.get("static_prefix", 0),
            prefix_boundary=payload.get("prefix_boundary", 0),
        )
        try:
            result = original(self, payload, on_token=on_token)
            frame.update({k: result.get(k) for k in fields})
            frame.update(
                output_sha256=token_hash(result["tokens"]),
                output_tokens=len(result["tokens"]),
            )
            return result
        except Exception as error:
            frame["error"] = type(error).__name__
            raise
        finally:
            frame.update(received=telemetry.clock(), pressure=memory.pressure())
            with writer, target.open("a") as stream:
                print(json.dumps(frame, allow_nan=False), file=stream)

    LoggedSession.request = request


def server(command, env, log, *, entry=__file__):
    """Launch a fresh private service with only the requested experimental policy."""
    if command[2] != "--serve" or command[3] not in (
        CONTROL,
        CANDIDATE,
        OWNER_WARM,
    ):
        raise ValueError("Unexpected HTTP queue profile")
    clean = {k: v for k, v in env.items() if not k.startswith("EVON_M2_")}
    clean.update(
        EVON_M2_EIGHT_PATH="vector",
        EVON_M2_BOUNDED_SHORT="1",
        EVON_M2_SHARD_LAYOUT="0",
    )
    return compare_local.server(
        [
            sys.executable,
            str(Path(entry).resolve()),
            *command[2:],
            "--context",
            "16384",
        ],
        clean,
        log,
    )


def overlap(frames):
    """Use actual native phase clocks. Finish an interval before an equal start."""
    boundaries = []
    for f in frames:
        if not f.get("prefill_forwards") and not f.get("output_tokens"):
            continue
        start = f["prefill_started"]
        end = f["decode_started"] + f["decode_seconds"]
        if not (0 < start <= end):
            raise ValueError("Invalid native request interval")
        if start < end:
            lane = f.get("http_queue_lane")
            boundaries.extend(((start, 1, lane), (end, -1, lane)))
    busy = set()
    peak = 0
    shared_wall = 0.0
    last = 0.0
    for at, change, lane in sorted(boundaries, key=lambda b: b[:2]):
        if len(busy) >= 2:
            shared_wall += at - last
        if change > 0:
            if lane in busy:
                raise ValueError("Two native requests mutated the same lane")
            busy.add(lane)
        else:
            busy.remove(lane)
        peak = max(peak, len(busy))
        last = at
    return dict(max_simultaneous_lanes=peak, overlapping_native_s=shared_wall)


def bind(arm, frozen):
    """Validate frozen ticket identities and join both HTTP turns to their native intervals."""
    trial = arm["trial"]
    pool_trials(
        [trial],
        {"trials": [r for r in frozen["trials"] if r["seed"] == arm["seed"]]},
    )
    ids = {
        r["id"]
        for case in trial["cases"]
        for r in case["requests"]
        if r.get("traced")
    }
    traces = {row["id"]: row for row in arm["traces"]}
    frames = [f for f in arm["frames"] if f["request_id"]]
    if (
        not ids
        or set(traces) != ids
        or {f["request_id"] for f in frames} != ids
        or len({f["worker_pid"] for f in arm["frames"]}) != 1
    ):
        raise ValueError("Missing HTTP evidence or repeated weight owner")
    if any("error" in f for f in frames):
        raise ValueError("A native request failed")
    timed = [f for f in frames if f["prefill_forwards"] or f["output_tokens"]]
    if any(
        (f["http_queue_lane"] is not None) != (arm["profile"] != CONTROL)
        for f in timed
    ):
        raise ValueError("Service did not use the recorded queue profile")
    return dict(
        **overlap(timed),
        http_turns=len(ids),
        native_warmups=sum(f["native_id"] == 0 for f in arm["frames"]),
        timed_warmups=sum(f["native_id"] == 0 for f in frames),
        total_queue_s=sum(t["queue_ms"] for t in traces.values()) / 1000,
        root_tokens_reused=sum(f["static_prefix_reused"] for f in timed),
        max_metal_bytes=max(f["metal_allocated_bytes"] for f in timed),
        strict_archive=all(
            f["qwen4_m2max_embedded"]
            and f["qwen4_m2max_archive_hits"]
            and f["qwen4_m2max_archive_misses"] == 0
            for f in timed
        ),
        normal_pressure=all(f["pressure"] == 1 for f in arm["frames"]),
    )


def run_arm(arm, build, frozen, checkpoint):
    """Retain every native frame and graded turn, including on failure."""
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory)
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
            path = home / "native-frames.jsonl"
            arm["frames"] = (
                [json.loads(s) for s in path.read_text().splitlines()]
                if path.is_file()
                else []
            )
            db = home / "workspace.sqlite3"
            arm["traces"] = Store(db).rows("traces") if db.is_file() else []
            log = home / "service.log"
            if log.is_file():
                arm["diagnostics"] = [
                    public_native_diagnostic(line)[:300]
                    for line in log.read_text(errors="replace").splitlines()
                    if line.startswith(
                        ("nano:", "Session failed:", "HTTP lane ", "error:")
                    )
                ]
            checkpoint()
    arm["timing"] = bind(arm, frozen)


def pair(control, candidate):
    """Apply the prospective advance rule to a matched pair."""
    before, after = control["trial"], candidate["trial"]
    gain = after["correct_per_minute"] / before["correct_per_minute"] - 1
    verified = all(
        a["warmup_passed"]
        and a["trial"]["passed"] == 8
        and a["timing"]["http_turns"] == 16
        and a["timing"]["normal_pressure"]
        and a["timing"]["strict_archive"]
        and not a["outside_cpu"]["contended"]
        for a in (control, candidate)
    )
    return dict(
        seed=control["seed"],
        correct_gain=gain,
        control_p95_s=before["p95_job_s"],
        candidate_p95_s=after["p95_job_s"],
        advance=bool(
            verified
            and gain >= 0.05
            and after["p95_job_s"] <= before["p95_job_s"]
            and candidate["timing"]["max_simultaneous_lanes"] >= 2
            and candidate["timing"]["root_tokens_reused"] > 0
        ),
    )


def trajectories(arm):
    """Index the ordered native token digests by graded case and HTTP turn."""
    by_id = {}
    for f in arm["frames"]:
        if f["request_id"] and f["native_id"] and f.get("output_tokens"):
            by_id.setdefault(f["request_id"], []).append(f["output_sha256"])
    return {
        (case["index"], turn): by_id[r["id"]]
        for case in arm["trial"]["cases"]
        for turn, r in enumerate(case["requests"])
    }


def owner_pair(control, candidate):
    """Check initialization count and the ordered native token hashes for every turn."""

    compared = pair(control, candidate)
    before, after = trajectories(control), trajectories(candidate)
    compared.update(
        control=control["profile"],
        changed_output_turns=[
            list(k) for k in sorted(before) if before[k] != after[k]
        ],
        same_cached_tokens=control["timing"]["root_tokens_reused"]
        == candidate["timing"]["root_tokens_reused"],
    )
    expected = 1 if control["profile"] == CONTROL else 4
    compared["advance"] = bool(
        compared["advance"]
        and len(before) == len(after) == 16
        and not compared["changed_output_turns"]
        and compared["same_cached_tokens"]
        and candidate["timing"]["native_warmups"] == 1
        and candidate["timing"]["timed_warmups"] == 0
        and control["timing"]["native_warmups"] == expected
    )
    return compared


def main():
    """Measure the preregistered schedule on the authenticated local machine."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--owner-warmup", action="store_true")
    args = parser.parse_args()
    build = Path(os.environ["EVON_LAYOUT_BUILD"])
    study = (
        STUDY.with_name("m2max-http-owner-warmup")
        if args.owner_warmup
        else STUDY
    )
    plan = json.loads((study / "plan.json").read_bytes())
    reference, receipt = reviewed(
        gate.ROOT / plan["inputs"]["native_reference"]
    )
    frozen = json.loads(agent.CONTROL.read_bytes())
    host = hardware.identity()
    archive = {
        p.name: digest(p) for p in (build / "bundle").iterdir() if p.is_file()
    }
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        host != reference["hardware"]
        or host != frozen["hardware"]
        or archive != reference["bundle_files"]
        or fusion != receipt["inputs_sha256"]["fusion"]
    ):
        raise ValueError(
            "Reference device, fusion library or Metal archive mismatch"
        )
    report = dict(
        hardware=host,
        bundle_files=archive,
        fusion_sha256=fusion,
        worker_sha256=digest(build / "native/bin/nano"),
        source_sha256=gate.source_digest(),
        arms=[],
        pairs=[],
        advance=False,
    )
    if args.owner_warmup:
        previous, _ = reviewed(gate.ROOT / plan["inputs"]["http_reference"])
        if previous["worker_sha256"] != report["worker_sha256"]:
            raise ValueError(
                "The owner warmup must use the previously tested native worker"
            )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    verify_models(config.model_path("target"), config.model_path("draft"))
    agent.server = server
    order = SEQUENCE
    if args.owner_warmup:
        profiles = (CONTROL, CANDIDATE, OWNER_WARM)
        order = [(1217, p) for p in profiles] + [
            (28301, p) for p in reversed(profiles)
        ]
    for seed, profile in order:
        wait_idle()
        arm = dict(
            seed=seed, profile=profile, outside_cpu={}, warmup_passed=None
        )
        report["arms"].append(arm)
        checkpoint()
        try:
            run_arm(arm, build, frozen, checkpoint)
        except (OSError, ValueError, RuntimeError) as error:
            arm["error"] = f"{type(error).__name__}: {error}"[:350]
            checkpoint()
            if memory.pressure() == 4:
                raise
        checkpoint()
    for seed in (1217, 28301):
        by_profile = {
            a["profile"]: a for a in report["arms"] if a["seed"] == seed
        }
        if any("error" in arm for arm in by_profile.values()):
            report["pairs"].append(
                dict(seed=seed, advance=False, incomplete=True)
            )
        elif args.owner_warmup:
            for name in (CONTROL, CANDIDATE):
                report["pairs"].append(
                    owner_pair(by_profile[name], by_profile[OWNER_WARM])
                )
        else:
            report["pairs"].append(
                pair(by_profile[CONTROL], by_profile[CANDIDATE])
            )
    report["advance"] = all(p["advance"] for p in report["pairs"])
    checkpoint()


def serve(argv, policy=verified_argument.install, extra_fields=()):
    """Start the requested private HTTP profile in its isolated process."""
    from evoninfer.cli import main as cli

    instrument(policy, extra_fields)
    if argv[0] in (CANDIDATE, OWNER_WARM):
        from experiments.private_http_queues import install

        install(owner_warmup=argv[0] == OWNER_WARM)
    return cli(argv[1:])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        raise SystemExit(serve(sys.argv[2:]))
    main()
