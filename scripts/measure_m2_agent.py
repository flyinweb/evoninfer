"""Measure a new EvonInfer policy against its current source build on one Mac."""

import argparse
import json
import os
import secrets
import socket
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import performance_lint as gate
from compare_local import server
from desktop_download import digest
from experiments.host_load import CpuContention, monitor, wait_idle
from perf_journal import save
from score_agent_trials import pool_trials

from evoninfer import benchmark, config, hardware, model_files
from evoninfer.client import Client
from evoninfer.connection import Connection

CONTROL = gate.ROOT / "docs/evidence/m2max-candidate-release-source-timing.json"


def run_seed(
    profile,
    seed,
    home,
    build,
    bundle,
    key,
    record,
    checkpoint,
    *,
    timed_cpu=False,
    record_contended=False,
):
    """Start a clean serving process with the frozen API workload and archive."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("NANO_", "NANOAGENT_", "NANOATTENTION_", "EVONINFER_", "FLINT_")
        )
    }
    env.update(
        EVONINFER_HOME=str(home),
        NANOAGENT_HOME=str(home),
        EVONINFER_BUILD=str(build),
        EVONINFER_API_KEY=key,
        NANO_TARGET_DIR=str(config.model_path("target")),
        NANO_DRAFT_DIR=str(config.model_path("draft")),
    )
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--serve",
        profile,
        "serve",
        "--prefix-first-tokens",
        "2048",
        "--port",
        str(port),
        "--qwen4-m2max-bundle",
        str(bundle),
        "--agent-profile",
        "throughput",
    ]
    with server(cmd, env, home / "service.log") as proc:
        endpoint = Connection(url, key)
        deadline = time.monotonic() + 150
        while True:
            try:
                endpoint.request("/v1/models")
                break
            except ConnectionError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(
                        f"{profile} server did not start"
                    ) from None
                time.sleep(0.3)
        warm = Client(url, key, "benchmark-warmup").turn(
            [dict(role="user", content="Reply only with 42.")], cap=32
        )
        record["warmup_passed"] = (warm.get("content") or "").strip() == "42"
        checkpoint()
        window = (
            monitor(record["outside_cpu"], enforce=not record_contended)
            if timed_cpu
            else nullcontext()
        )
        try:
            with window:
                record["trial"] = benchmark.measure(url, key, seed, 8, 4, 160)
        finally:
            if profile == "anchor-formats":
                counters = home / "format-counters.jsonl"
                record["formats"] = (
                    [
                        json.loads(line)
                        for line in counters.read_text().splitlines()
                    ]
                    if counters.exists()
                    else []
                )
            if profile in {
                "joint-suffix",
                "serial-replay",
                "resident",
                "resident-vector",
            }:
                counters = home / "joint-counters.jsonl"
                record["joint"] = (
                    [
                        json.loads(line)
                        for line in counters.read_text().splitlines()
                    ]
                    if counters.exists()
                    else []
                )
            checkpoint()
        result = record["trial"]
        print(
            profile,
            seed,
            result["passed"],
            round(result["correct_per_minute"], 3),
            flush=True,
        )


def summarize(arms, reference, candidate):
    """Pool each independent cohort with the original case fingerprints."""
    result = {}
    for name, seeds in {**gate.GROUPS, "pooled": gate.SEEDS}.items():
        frozen = {
            "trials": [t for t in reference["trials"] if t["seed"] in seeds]
        }
        samples = [r for r in arms if r["seed"] in seeds]
        profiles = {"historical": [r["fused"] for r in frozen["trials"]]}
        for profile in ("control", candidate):
            profiles[profile] = [
                r["trial"] for r in samples if r["profile"] == profile
            ]
        scores = {}
        for profile, trials in profiles.items():
            pooled = pool_trials(trials, frozen)
            scores[profile] = {k: v for k, v in pooled.items() if k != "seeds"}
        new = scores[candidate]
        for profile in ("control", "historical"):
            base = scores[profile]
            new[f"gain_vs_{profile}"] = (
                new["correct_per_minute"] / base["correct_per_minute"] - 1
                if base["correct_per_minute"]
                else None
            )
        result[name] = scores
    return result


def measure_pairs(report, candidate, run, checkpoint, retry):
    """Keep the first uncontended pair for each seed and retain every retry."""
    for index, seed in enumerate(gate.SEEDS):
        profiles = ("control", candidate)
        order = profiles[::-1] if index % 2 else profiles
        while True:
            if retry:
                wait_idle()
            start = len(report["arms"])
            try:
                for profile in order:
                    arm = dict(seed=seed, profile=profile, warmup_passed=None)
                    report["arms"].append(arm)
                    checkpoint()
                    run(arm)
            except CpuContention:
                if not retry:
                    raise
                report["discarded_pairs"].append(report["arms"][start:])
                del report["arms"][start:]
                checkpoint()
                continue
            break


def main():
    """Record every warmup, ticket, request and matched scoring decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    load_mode = parser.add_mutually_exclusive_group()
    load_mode.add_argument(
        "--retry-contended-pairs",
        action="store_true",
        help="Preserve and repeat the whole seed pair after measured outside CPU contention",
    )
    load_mode.add_argument(
        "--record-contended",
        action="store_true",
        help="Finish each arm under observed load for quality diagnostics only",
    )
    parser.add_argument(
        "--match-argument-control",
        action="store_true",
        help="Pair the candidate with the ordinary argument policy on the same worker",
    )
    parser.add_argument(
        "--candidate",
        choices=[
            "argument-block",
            "anchor-formats",
            "terminal-tiles",
            "joint-suffix",
            "serial-replay",
            "resident",
            "resident-vector",
        ],
        required=True,
    )
    parser.add_argument(
        "--stable-oracle",
        type=Path,
        help="Reviewed three-turn oracle for the resident-vector worker",
    )
    args = parser.parse_args()
    if args.match_argument_control and not (
        (args.candidate == "anchor-formats" and args.record_contended)
        or args.candidate == "terminal-tiles"
    ):
        parser.error(
            "A matched argument control requires terminal-tiles or a recorded anchor-formats diagnostic"
        )
    if (args.candidate == "resident-vector") != bool(args.stable_oracle):
        parser.error(
            "--stable-oracle is required only with the resident-vector profile"
        )
    build = Path(os.environ["EVON_BASE_BUILD"]).resolve()
    bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    reference = json.loads(CONTROL.read_bytes())
    host = hardware.identity()
    if host != reference["hardware"]:
        raise ValueError(
            "The measured hardware or OS differs from the reference"
        )
    native_hash = digest(build / "native/bin/nano")
    fusion_hash = digest(build / "fusion/release/libnano_inferd_core.dylib")
    manifest = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    source_hash = gate.source_digest()
    if (
        native_hash != reference["native_sha256"]
        or fusion_hash != reference["fusion_sha256"]
        or manifest != reference["bundle_files"]
        or source_hash != reference["source_sha256"]
    ):
        raise ValueError(
            "Reference source, native worker, fusion library or Metal archive changed"
        )
    report = dict(
        hardware=host,
        source_sha256=source_hash,
        native_sha256=native_hash,
        fusion_sha256=fusion_hash,
        bundle_files=manifest,
        profile=args.candidate,
        protocol=gate.PROTOCOL,
        arms=[],
    )
    if args.record_contended:
        report["timing_mode"] = "loaded-diagnostic"
    if args.match_argument_control:
        report["control_policy"] = "argument-block on the same candidate worker"

    def checkpoint():
        save(args.output, report)

    checkpoint()
    for role, path in (
        ("MLX Q4", config.model_path("target")),
        ("DFlash2", config.model_path("draft")),
    ):
        for entry in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    candidate_build, candidate_bundle = build, bundle
    if args.candidate == "anchor-formats":
        candidate_build = Path(os.environ["EVON_ANCHOR_BUILD"]).resolve()
        report["candidate_native_sha256"] = digest(
            candidate_build / "native/bin/nano"
        )
        checkpoint()
    if args.candidate in {
        "joint-suffix",
        "serial-replay",
        "resident",
        "resident-vector",
    }:
        from experiments.joint_verify import oracle

        candidate_build = Path(os.environ["EVON_JOINT_BUILD"]).resolve()
        candidate_bundle = candidate_build / "bundle"
        report["candidate_native_sha256"] = digest(
            candidate_build / "native/bin/nano"
        )
        report["candidate_bundle_files"] = {
            p.name: digest(p) for p in candidate_bundle.iterdir() if p.is_file()
        }
        if args.stable_oracle:
            from check_m2_uplift import reviewed

            stable, proof = reviewed(args.stable_oracle)
            if (
                stable["candidate_sha256"] != report["candidate_native_sha256"]
                or proof["inputs_sha256"]["candidate_library"]
                != report["candidate_bundle_files"]["pipelines.metallib"]
                or proof["inputs_sha256"]["candidate_manifest"]
                != report["candidate_bundle_files"]["manifest.json"]
                or stable["hardware"] != host
            ):
                raise ValueError(
                    "The reviewed oracle describes a different resident worker"
                )
            report["oracle"] = stable["oracle"]
            report["oracle_sha256"] = proof["case_sha256"]
            checkpoint()
        else:
            oracle(
                build,
                candidate_build,
                bundle,
                candidate_bundle,
                report,
                checkpoint,
                serial_oracle=args.candidate in {"serial-replay", "resident"},
                resident=args.candidate == "resident",
            )
    key = secrets.token_urlsafe(32)
    if args.retry_contended_pairs:
        report["discarded_pairs"] = []

    timed_cpu = args.retry_contended_pairs or args.record_contended

    def run(arm):
        profile = arm["profile"]
        matched = args.match_argument_control and profile == "control"
        served = "argument-block" if matched else profile
        if args.match_argument_control:
            arm["served_profile"] = served
        with tempfile.TemporaryDirectory() as home:
            try:
                arm["outside_cpu"] = {}
                conditions = (
                    nullcontext() if timed_cpu else monitor(arm["outside_cpu"])
                )
                with conditions:
                    run_seed(
                        served,
                        arm["seed"],
                        Path(home),
                        build
                        if profile == "control" and not matched
                        else candidate_build,
                        bundle if profile == "control" else candidate_bundle,
                        key,
                        arm,
                        checkpoint,
                        timed_cpu=timed_cpu,
                        record_contended=args.record_contended,
                    )
            except Exception as error:
                arm["error"] = type(error).__name__ + ": " + str(error)
                raise
            finally:
                checkpoint()

    measure_pairs(
        report, args.candidate, run, checkpoint, args.retry_contended_pairs
    )
    report["cohorts"] = summarize(report["arms"], reference, args.candidate)
    if source_hash != gate.source_digest():
        raise ValueError("Serving sources changed during measurement")
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        if sys.argv[2] == "argument-block":
            from experiments.verified_argument import install

            install()
        elif sys.argv[2] == "terminal-tiles":
            from experiments.terminal_tiles import install

            install()
        elif sys.argv[2] == "anchor-formats":
            from experiments.anchor_formats import install

            install()
        elif sys.argv[2] in {"resident", "resident-vector"}:
            from experiments.resident_suffix import install

            install()
        elif sys.argv[2] in {"joint-suffix", "serial-replay"}:
            from experiments.joint_verify import install

            install()
        elif sys.argv[2] != "control":
            raise SystemExit("Unknown experimental server profile")
        from evoninfer.cli import main as cli

        raise SystemExit(cli(sys.argv[3:]))
    main()
