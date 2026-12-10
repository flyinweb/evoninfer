"""Check the single-launch hyper gate through real four-client Agent API tickets."""

import argparse
import json
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from statistics import median

import compare_local
import measure_m2_agent as agent
import performance_lint as gate
from desktop_download import digest
from experiments.host_load import INTERVAL, contention, sample
from perf_journal import save
from score_agent_trials import pool_trials

from evoninfer import config, hardware, model_files


def instrument():
    """Capture only numeric per-request operator counters in each temporary service."""
    from experiments import verified_argument

    from evoninfer.engine.sessions import ConversationPool

    verified_argument.install()
    original = ConversationPool.observe_native
    path = Path(os.environ["EVONINFER_HOME"]) / "gate-counts.jsonl"

    def observe(self, reply):
        original(self, reply)
        if "tokens" in reply:
            with path.open("a") as stream:
                print(
                    json.dumps(
                        {
                            name: reply[name]
                            for name in (
                                "id",
                                "eight_path_calls",
                                "prefill_forwards",
                                "qwen4_m2max_archive_misses",
                            )
                        }
                    ),
                    file=stream,
                )

    ConversationPool.observe_native = observe


def measured_server(command, env, log):
    """Keep the standard API and lifecycle while selecting the measured native path."""
    if command[2] != "--serve" or command[3] not in ("original", "vector"):
        raise ValueError("Unexpected serving target for the gate comparison")
    return compare_local.server(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--serve",
            *command[4:],
        ],
        dict(env, EVON_M2_EIGHT_PATH=command[3]),
        log,
    )


def watch(arm, started, stop, sampling_errors):
    """Sample other processes until the whole API arm has ended."""
    try:
        while True:
            arm["outside_cpu"].append(
                dict(
                    elapsed_s=round(time.monotonic() - started, 2),
                    **sample(),
                )
            )
            if stop.wait(INTERVAL):
                break
    except Exception as exc:
        sampling_errors.append(type(exc).__name__)


def main():
    """Preserve correctness even when other work on the Mac invalidates a timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(agent.CONTROL.read_bytes())
    if (
        hardware.identity() != frozen["hardware"]
        or gate.source_digest() != frozen["source_sha256"]
    ):
        raise ValueError("The reference hardware or serving sources changed")
    build = Path(os.environ["EVON_EIGHT_BUILD"]).resolve()
    bundle = build / "bundle"
    for role, path in (
        ("MLX Q4", config.model_path("target")),
        ("DFlash2", config.model_path("draft")),
    ):
        for entry in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    report = dict(
        hardware=hardware.identity(),
        native_sha256=digest(build / "native/bin/nano"),
        bundle_files={
            p.name: digest(p) for p in bundle.iterdir() if p.is_file()
        },
        arms=[],
    )
    save(args.output, report)
    agent.server = measured_server
    # Keep CPU telemetry outside the native and HTTP work for both arms.
    with tempfile.TemporaryDirectory() as temp:
        for index, seed in enumerate(gate.SEEDS):
            order = (
                ("original", "vector")
                if index % 2 == 0
                else ("vector", "original")
            )
            for name in order:
                directory = Path(temp) / f"{seed}-{name}"
                directory.mkdir(mode=0o700)
                arm = dict(
                    seed=seed, profile=name, warmup_passed=None, outside_cpu=[]
                )
                report["arms"].append(arm)
                stop = threading.Event()
                started = time.monotonic()
                sampling_errors = []

                thread = threading.Thread(
                    target=watch,
                    args=(arm, started, stop, sampling_errors),
                    daemon=True,
                )
                thread.start()
                try:
                    agent.run_seed(
                        name,
                        seed,
                        directory,
                        build,
                        bundle,
                        secrets.token_urlsafe(28),
                        arm,
                        lambda: save(args.output, report),
                    )
                except Exception as exc:
                    arm["error"] = type(exc).__name__
                    service_log = directory / "service.log"
                    if service_log.is_file():
                        # The local diagnostic may contain paths. Publish its digest only.
                        logs = gate.ROOT / ".build/performance/failed-starts"
                        logs.mkdir(mode=0o700, parents=True, exist_ok=True)
                        saved = (
                            logs
                            / f"{args.output.parent.name}-{seed}-{name}.log"
                        )
                        with (
                            saved.open("xb") as dst,
                            service_log.open("rb") as src,
                        ):
                            os.fchmod(dst.fileno(), 0o600)
                            shutil.copyfileobj(src, dst)
                        arm["server_log_sha256"] = digest(saved)
                    raise
                finally:
                    stop.set()
                    thread.join()
                    arm["outside_cpu"].append(
                        dict(
                            elapsed_s=round(time.monotonic() - started, 2),
                            **sample(),
                        )
                    )
                    arm["contended"] = contention(
                        arm["outside_cpu"], 25 * report["hardware"]["cpu_cores"]
                    )
                    if sampling_errors:
                        arm["sampling_error"] = sampling_errors
                    counters = directory / "gate-counts.jsonl"
                    arm["native_counts"] = (
                        [
                            json.loads(line)
                            for line in counters.read_text().splitlines()
                        ]
                        if counters.exists()
                        else []
                    )
                    save(args.output, report)
                if (
                    sampling_errors
                    or not arm["native_counts"]
                    or any(
                        row["qwen4_m2max_archive_misses"]
                        for row in arm["native_counts"]
                    )
                ):
                    raise ValueError(
                        "Missing case telemetry or an uncompiled pipeline"
                    )
    report["cohorts"] = {}
    for group, seeds in {**gate.GROUPS, "pooled": gate.SEEDS}.items():
        original = {
            "trials": [t for t in frozen["trials"] if t["seed"] in seeds]
        }
        totals = {}
        for name in ("original", "vector"):
            arms = [
                a
                for a in report["arms"]
                if a["seed"] in seeds and a["profile"] == name
            ]
            totals[name] = pool_trials([a["trial"] for a in arms], original)
            totals[name].update(
                contended_arms=sum(a["contended"] for a in arms),
                gate_calls=sum(
                    r["eight_path_calls"]
                    for a in arms
                    for r in a["native_counts"]
                ),
                median_outside_cpu=median(
                    s["total_cpu_pct"] for a in arms for s in a["outside_cpu"]
                ),
            )
        report["cohorts"][group] = totals
    save(args.output, report)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        from evoninfer.cli import main as cli

        instrument()
        raise SystemExit(cli(sys.argv[2:]))
    main()
