"""Compare source workers under the two-seed recurrent Mac record workload."""

import argparse
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import recurrent_agent
import site_peak
from check_m2_uplift import reviewed
from compare_local import server
from desktop_download import digest
from experiments.host_load import contention
from measure_m2_gate_agent import watch
from perf_journal import save

from evoninfer import benchmark, config, hardware, model_files
from evoninfer.connection import Connection


@contextmanager
def source_server(build, profile, arguments, *, instrument=False):
    """Open one fresh source server and its private home for a measured gate."""
    with tempfile.TemporaryDirectory() as temp, socket.socket() as probe:
        home = Path(temp)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        key = secrets.token_hex(32)
        endpoint = Connection(f"http://127.0.0.1:{port}/v1", key)
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                (
                    "NANO_",
                    "NANOAGENT_",
                    "NANOATTENTION_",
                    "EVONINFER_",
                    "FLINT_",
                )
            )
        }
        env.update(
            EVONINFER_BUILD=str(build),
            EVONINFER_HOME=temp,
            EVONINFER_API_KEY=key,
            NANO_TARGET_DIR=str(config.model_path("target")),
            NANO_DRAFT_DIR=str(config.model_path("draft")),
            EVON_M2_EIGHT_PATH=profile,
        )
        runner = (
            "measure_m2_gate_agent.py" if instrument else "measure_m2_agent.py"
        )
        command = [
            sys.executable,
            str(Path(__file__).with_name(runner)),
            "--serve",
            *([] if instrument else ["argument-block"]),
            "serve",
            "--port",
            str(port),
            *arguments,
            "--qwen4-m2max-bundle",
            str(build / "bundle"),
        ]
        with server(command, env, home / "service.log") as proc:
            deadline = time.monotonic() + 150
            while True:
                try:
                    endpoint.request("/v1/models", timeout=3)
                    break
                except ConnectionError:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(
                            "Recurrent source service failed to start"
                        ) from None
                    time.sleep(0.3)
            yield f"http://127.0.0.1:{port}/v1", key, home


def trial(args, seed, profile, arm, report):
    """Charge the full timed conversation while retaining the separate two-turn warmup."""
    options = [
        "--context",
        "16384",
        "--max-tokens",
        "4096",
        "--effort",
        "low",
        "--slots",
        "8",
    ]
    with source_server(args.build, profile, options) as (url, key, _):
        arm["warmup"] = benchmark.measure(url, key, seed + 100, 1, 1, 160)
        save(args.output, report)
        if arm["warmup"]["passed"] != 1:
            return
        stop = threading.Event()
        errors = []
        arm["outside_cpu"] = []
        sampler = threading.Thread(
            target=watch,
            args=(arm, time.monotonic(), stop, errors),
            daemon=True,
        )
        sampler.start()
        try:
            arm["trial"] = recurrent_agent.measure(
                url,
                seed,
                16,
                "low",
                hint_width=32,
                warmup=1,
                compact=True,
                capture=True,
                api_key=key,
            )
        finally:
            stop.set()
            sampler.join()
            arm["sampling_errors"] = errors
            arm["contended"] = contention(
                arm["outside_cpu"], 25 * report["hardware"]["cpu_cores"]
            )
            save(args.output, report)


def main():
    """Bind both independent processes per profile to the tested native build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--api-ledger", required=True, type=Path)
    args = parser.parse_args()
    args.build = Path(os.environ["EVON_EIGHT_BUILD"]).resolve()
    api, _ = reviewed(args.api_ledger)
    if (
        hardware.identity() != api["hardware"]
        or digest(args.build / "native/bin/nano") != api["native_sha256"]
        or {
            p.name: digest(p)
            for p in (args.build / "bundle").iterdir()
            if p.is_file()
        }
        != api["bundle_files"]
    ):
        raise ValueError("The tested API worker or Metal archive changed")
    for role, path in (
        ("MLX Q4", config.model_path("target")),
        ("DFlash2", config.model_path("draft")),
    ):
        for file in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / file["path"], file, lambda: None)
    report = dict(
        hardware=api["hardware"],
        native_sha256=api["native_sha256"],
        bundle_files=api["bundle_files"],
        build_type="source experiment",
        protocol="recurrent-single-v1",
        api_ledger_sha256=digest(args.api_ledger),
        arms=[],
    )
    save(args.output, report)
    for seed, profiles in zip(
        site_peak.SEEDS,
        (("original", "vector"), ("vector", "original")),
        strict=True,
    ):
        for profile in profiles:
            arm = dict(seed=seed, profile=profile)
            report["arms"].append(arm)
            save(args.output, report)
            trial(args, seed, profile, arm, report)
            if "trial" in arm:
                t = arm["trial"]
                if len(t["cases"]) != 16 or t["passed"] != sum(
                    c["passed"] for c in t["cases"]
                ):
                    raise ValueError("Incomplete recurrent ledger")
                for case in t["cases"]:
                    site_peak.check_turns(case)
                print(
                    profile,
                    seed,
                    t["passed"],
                    round(t["elapsed_s"], 2),
                    flush=True,
                )
    report["profiles"] = {}
    for profile in ("original", "vector"):
        arms = [a for a in report["arms"] if a["profile"] == profile]
        if all("trial" in a for a in arms):
            trials = [a["trial"] for a in arms]
            seconds = sum(t["elapsed_s"] for t in trials)
            passed = sum(t["passed"] for t in trials)
            report["profiles"][profile] = dict(
                passed=passed,
                requested=32,
                elapsed_s=seconds,
                correct_jobs_per_min=60 * passed / seconds,
                output_tokens=sum(t["output_tokens"] for t in trials),
                contended=any(
                    a["contended"] or a["sampling_errors"] for a in arms
                ),
            )
    save(args.output, report)


if __name__ == "__main__":
    main()
