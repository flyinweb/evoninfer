"""Measure bounded Qwen target verification on complete, fingerprinted Agent jobs."""

import argparse
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path

import compare_local
import measure_m2_agent as agent
import performance_lint as gate
from check_m2_short_state import ORACLE, check
from check_m2_uplift import reviewed
from desktop_download import digest
from perf_journal import save

from evoninfer import config, hardware, model_files


def instrument():
    """Bind each native selection to its HTTP trace without recording content."""
    from experiments import verified_argument

    from evoninfer.engine.sessions import ConversationPool
    from evoninfer.telemetry import ACTIVE

    verified_argument.install()
    original = ConversationPool.observe_native
    counts = Path(os.environ["EVONINFER_HOME"]) / "bounded-frames.jsonl"

    def observe(self, reply):
        original(self, reply)
        if "tokens" not in reply:
            return
        active = ACTIVE.get()
        row = dict(request_id=active.data["id"] if active else None)
        for key in (
            "bounded_prefills",
            "bounded_verifies",
            "eight_path_calls",
            "qwen4_m2max_embedded",
            "qwen4_m2max_archive_hits",
            "qwen4_m2max_archive_misses",
        ):
            row[key] = reply[key]
        with counts.open("a") as stream:
            print(json.dumps(row), file=stream)

    ConversationPool.observe_native = observe


def measured_server(command, env, log):
    """Use the same vector worker, runbook and proposal policy in both arms."""
    if command[2] != "--serve" or command[3] not in ("control", "bounded"):
        raise ValueError("Unexpected serving profile")
    clean = {k: v for k, v in env.items() if not k.startswith("EVON_M2_")}
    return compare_local.server(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--serve",
            *command[4:],
        ],
        dict(
            clean,
            EVON_M2_EIGHT_PATH="vector",
            EVON_M2_BOUNDED_SHORT="1" if command[3] == "bounded" else "0",
        ),
        log,
    )


def bind_frames(arm):
    """Require every measured request to be present and the exact archive to be active."""
    completed = [
        r for c in arm["trial"]["cases"] for r in c["requests"] if "usage" in r
    ]
    measured = {r["id"] for r in completed}
    if len(measured) != len(completed) or any(
        not r.get("traced") or not r["id"] for r in completed
    ):
        raise ValueError("A completed API call lacks a distinct trace")
    frames = [r for r in arm["frames"] if r["request_id"] in measured]
    if not measured or measured != {r["request_id"] for r in frames}:
        raise ValueError("Missing native counters for a measured API request")
    if any(
        r["qwen4_m2max_embedded"] != 1
        or r["qwen4_m2max_archive_hits"] <= 0
        or r["qwen4_m2max_archive_misses"]
        for r in frames
    ):
        raise ValueError("A measured frame bypassed the pinned archive")
    totals = {
        k: sum(r[k] for r in frames)
        for k in ("bounded_prefills", "bounded_verifies", "eight_path_calls")
    }
    if arm["profile"] == "control" and (
        totals["bounded_prefills"] or totals["bounded_verifies"]
    ):
        raise ValueError("Control executed a candidate branch")
    arm["measured_frame_totals"] = dict(
        requests=len(measured), frames=len(frames), **totals
    )


def main():
    """Use the exact reviewed numerical oracle and complete all eight seed pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    args = parser.parse_args()
    state, state_receipt = reviewed(args.state)
    trajectory, audit = reviewed(args.trajectory)
    frozen = json.loads(agent.CONTROL.read_bytes())
    build = Path(os.environ["EVON_EIGHT_BUILD"]).resolve()
    bundle = build / "bundle"
    manifest = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    host = hardware.identity()
    worker = digest(build / "native/bin/nano")
    source = gate.source_digest()
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        check(state, state_receipt, reviewed(ORACLE)[0])
        or state["bundle_files"] != manifest
        or state["worker_sha256"] != worker
        or trajectory["worker_sha256"] != worker
        or audit["inputs_sha256"]["vector_reference"] != digest(args.state)
        or source != frozen["source_sha256"]
        or fusion != frozen["fusion_sha256"]
        or any(rec["hardware"] != host for rec in (state, trajectory, frozen))
    ):
        raise ValueError(
            "The measured hardware or worker differs from its independent oracles"
        )
    for role, label in (("target", "MLX Q4"), ("draft", "DFlash2")):
        for entry in model_files.catalog()[label]["files"]:
            model_files.verify_file(
                config.model_path(role) / entry["path"], entry, lambda: None
            )
    report = dict(
        hardware=host,
        source_sha256=source,
        native_sha256=worker,
        fusion_sha256=fusion,
        bundle_files=manifest,
        timing_mode="loaded-diagnostic",
        profile="bounded",
        state_sha256=digest(args.state),
        trajectory_sha256=digest(args.trajectory),
        protocol=gate.PROTOCOL,
        arms=[],
    )
    save(args.output, report)
    key = secrets.token_urlsafe(32)
    agent.server = measured_server

    def checkpoint():
        save(args.output, report)

    def run(arm):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            arm["outside_cpu"] = {}
            try:
                agent.run_seed(
                    arm["profile"],
                    arm["seed"],
                    home,
                    build,
                    bundle,
                    key,
                    arm,
                    checkpoint,
                    timed_cpu=True,
                    record_contended=True,
                )
            finally:
                logfile = home / "bounded-frames.jsonl"
                arm["frames"] = (
                    [
                        json.loads(line)
                        for line in logfile.read_text().splitlines()
                    ]
                    if logfile.is_file()
                    else []
                )
                checkpoint()
            bind_frames(arm)
            checkpoint()

    agent.measure_pairs(report, "bounded", run, checkpoint, False)
    report["cohorts"] = agent.summarize(report["arms"], frozen, "bounded")
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        from evoninfer.cli import main as cli

        instrument()
        raise SystemExit(cli(sys.argv[2:]))
    main()
