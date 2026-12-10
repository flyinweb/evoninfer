"""Compare the pinned stock server and fused runtime serially on one GPU."""

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import energy
import performance_lint as gate

from evoninfer import config, hardware, model_files
from evoninfer.benchmark import measure
from evoninfer.client import Client
from evoninfer.connection import Connection
from evoninfer.instance import model_lease

PIN = "3177694056381261e505c0d22058c545f5eae271"


@contextlib.contextmanager
def server(command, env, log):
    """Own and stop only the ephemeral API and worker started for this trial."""
    with log.open("wb") as out:
        proc = subprocess.Popen(
            command,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def main():
    """Run each seed with matched inputs, reversed order and isolated state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-checkout", type=Path, required=True)
    parser.add_argument("--stock-binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stock-control",
        type=Path,
        help="Reuse same-machine stock trials for matching seeds. New seeds still run both arms.",
    )
    parser.add_argument(
        "--energy",
        action="store_true",
        help="Sample macOS CPU and GPU energy on both fresh arms.",
    )
    parser.add_argument(
        "--prefix-first-tokens",
        type=int,
        choices=(256, 512, 1024, 2048),
        default=2048,
    )
    parser.add_argument(
        "--performance-gate",
        action="store_true",
        help="Run the fixed eight-seed promotion protocol with upstream cartridge caching.",
    )
    parser.add_argument(
        "--record-study",
        action="store_true",
        help="Finish a complete research record even when its recorded promotion verdict is negative. The release lint independently enforces that verdict.",
    )
    parser.add_argument(
        "--qwen4-m2max-bundle",
        type=Path,
        help="Measure the M2 Max bundle with scoped checkpoints, verified request proposals and bounded continuation repair.",
    )
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--reference-lines", type=int, default=160)
    parser.add_argument("--seed", type=int, action="append")
    args = parser.parse_args()
    if not (
        1 <= args.clients <= 16
        and 1 <= args.jobs <= 128
        and 0 <= args.reference_lines <= 600
    ):
        parser.error("Out-of-range trial size")
    checkout = args.stock_checkout.resolve()
    rev = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if args.record_study and not args.performance_gate:
        parser.error(
            "--record-study requires the complete performance-gate protocol"
        )
    if args.performance_gate:
        if (
            args.stock_control
            or args.seed
            or args.energy
            or args.prefix_first_tokens != 2048
            or (args.jobs, args.clients, args.reference_lines) != (8, 4, 160)
        ):
            parser.error(
                "Performance gates require the complete fixed protocol and fresh controls"
            )
        if subprocess.run(
            ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"]
        ).returncode:
            parser.error("The reference checkout has local modifications")
    expected_rev = gate.STOCK if args.performance_gate else PIN
    if rev != expected_rev:
        parser.error("The stock checkout differs from the release pin")
    target, draft = config.model_path("target"), config.model_path("draft")
    key = secrets.token_urlsafe(32)

    def binary_hash(path):
        with path.open("rb") as binary:
            return hashlib.file_digest(binary, "sha256").hexdigest()

    def source_hash():
        digest = hashlib.sha256()
        root = Path(config.__file__).parent
        for source in sorted(root.rglob("*.py")) + [config.DATA / "qwen4.json"]:
            digest.update(
                str(source.relative_to(root)).encode()
                + b"\0"
                + source.read_bytes()
            )
        return digest.hexdigest()

    report = {
        "serving_sources_sha256": source_hash(),
        "stock_sha256": binary_hash(args.stock_binary),
        "fused_sha256": binary_hash(config.build_dir() / "native/bin/nano"),
        "upstream": rev,
        "target": config.MODEL_FILES["target"][1],
        "draft": config.MODEL_FILES["draft"][1],
        "context": 16384,
        "fused_first_checkpoint": args.prefix_first_tokens,
        "output_cap": 256,
        "reasoning": "off",
        "warmup": "one generative request per process",
        "trials": [],
    }
    if args.performance_gate:
        for name, directory in (("MLX Q4", target), ("DFlash2", draft)):
            for entry in model_files.catalog()[name]["files"]:
                model_files.verify_file(
                    directory / entry["path"], entry, lambda: None
                )
        report.update(
            protocol=gate.PROTOCOL,
            warmups=[],
            hardware=hardware.identity(),
            source_sha256=gate.source_digest(),
            weights_sha256=gate.locked_weight_digest(),
            native_sha256=report["fused_sha256"],
            fusion_sha256=binary_hash(config.native_library()),
            profile="m2max-agent" if args.qwen4_m2max_bundle else "default",
        )
        if args.qwen4_m2max_bundle:
            report["bundle_files"] = {
                p.name: binary_hash(p)
                for p in sorted(args.qwen4_m2max_bundle.iterdir())
                if p.is_file()
            }
    if args.energy and args.stock_control:
        parser.error("Energy sampling requires fresh matched controls")
    meter = energy.build_meter() if args.energy else None
    stock_trials = {}
    if args.stock_control:
        prior = json.loads(args.stock_control.read_text())
        for key_name in (
            "stock_sha256",
            "upstream",
            "target",
            "draft",
            "context",
            "output_cap",
            "reasoning",
            "warmup",
        ):
            if prior.get(key_name) != report[key_name]:
                parser.error("Control differs in " + key_name)
        for trial in prior["trials"]:
            control = trial["stock"]
            if (
                control["jobs"],
                control["clients"],
                control["reference_lines"],
            ) == (args.jobs, args.clients, args.reference_lines):
                stock_trials[trial["seed"]] = control
        report["stock_control_sha256"] = binary_hash(args.stock_control)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)

    for index, seed in enumerate(
        gate.SEEDS if args.performance_gate else args.seed or [1208, 1209]
    ):
        paired = {}
        for build in (
            ("stock", "fused") if index % 2 == 0 else ("fused", "stock")
        ):
            if build == "stock" and seed in stock_trials:
                paired[build] = stock_trials[seed]
                print("Reused pinned stock control", seed, flush=True)
                continue
            with tempfile.TemporaryDirectory() as home:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                url = f"http://127.0.0.1:{port}/v1"
                env = {
                    **{
                        k: v
                        for k, v in os.environ.items()
                        if not args.performance_gate
                        or not k.startswith(
                            (
                                "NANO_",
                                "NANOAGENT_",
                                "NANOATTENTION_",
                                "EVONINFER_",
                            )
                        )
                    },
                    "EVONINFER_HOME": home,
                    "NANOAGENT_HOME": home,
                    "EVONINFER_API_KEY": key,
                    "NANOATTENTION_API_KEY": key,
                    "NANO_TARGET_DIR": str(target),
                    "NANO_DRAFT_DIR": str(draft),
                }
                cmd = (
                    [
                        sys.executable,
                        "-m",
                        "evoninfer",
                        "serve",
                        "--prefix-first-tokens",
                        str(args.prefix_first_tokens),
                        "--port",
                        str(port),
                    ]
                    if build == "fused"
                    else [
                        sys.executable,
                        str(checkout / "tools/qwen4_adapter.py"),
                        str(target),
                        "--binary",
                        str(args.stock_binary.resolve()),
                        "--draft",
                        str(draft),
                        "--context",
                        "16384",
                        "--port",
                        str(port),
                    ]
                )
                if args.performance_gate and build == "stock":
                    cmd.extend(
                        [
                            "--cache-dir",
                            str(Path(home) / "cartridges"),
                            "--cache-max-gb",
                            "12",
                            "--cache-min-tokens",
                            "256",
                        ]
                    )
                if build == "fused":
                    env["EVONINFER_BUILD"] = str(config.build_dir())
                    if args.qwen4_m2max_bundle:
                        cmd.extend(
                            [
                                "--qwen4-m2max-bundle",
                                str(args.qwen4_m2max_bundle.resolve()),
                            ]
                        )
                        cmd.extend(["--agent-profile", "throughput"])
                ownership = (
                    model_lease(target)
                    if build == "stock"
                    else contextlib.nullcontext()
                )
                with (
                    ownership,
                    server(cmd, env, Path(home) / "service.log") as proc,
                ):
                    endpoint = Connection(url, key)
                    deadline = time.monotonic() + 150
                    while True:
                        try:
                            endpoint.request("/v1/models")
                            break
                        except ConnectionError as exc:
                            if (
                                proc.poll() is not None
                                or time.monotonic() > deadline
                            ):
                                raise RuntimeError(
                                    f"{build} startup failed"
                                ) from exc
                            time.sleep(0.3)
                    warm = Client(url, key, "benchmark-warmup").turn(
                        [dict(role="user", content="Reply only with 42.")],
                        cap=32,
                    )
                    if args.performance_gate:
                        report["warmups"].append(
                            dict(
                                seed=seed,
                                arm=build,
                                passed=(warm.get("content") or "").strip()
                                == "42",
                            )
                        )
                        save()
                    with energy.sample(meter) as counters:
                        paired[build] = measure(
                            url,
                            key,
                            seed,
                            args.jobs,
                            args.clients,
                            args.reference_lines,
                        )
                    if counters:
                        passed = paired[build]["passed"]
                        paired[build]["energy"] = dict(
                            **counters,
                            cpu_gpu_j_per_correct_job=sum(counters.values())
                            / passed
                            if passed
                            else None,
                        )
                    print(
                        build,
                        seed,
                        paired[build]["passed"],
                        "/",
                        args.jobs,
                        round(paired[build]["correct_per_minute"], 3),
                        "correct/min",
                        flush=True,
                    )
        baseline, new = paired["stock"], paired["fused"]
        if [c["input_sha256"] for c in baseline["cases"]] != [
            c["input_sha256"] for c in new["cases"]
        ]:
            raise RuntimeError("Mismatched inputs")
        report["trials"].append(
            dict(
                seed=seed,
                order=list(paired),
                stock_reused=seed in stock_trials,
                **paired,
            )
        )
        save()
    if source_hash() != report["serving_sources_sha256"]:
        raise RuntimeError("Serving sources changed during measurement")
    if args.performance_gate and (
        gate.source_digest() != report["source_sha256"]
        or binary_hash(config.build_dir() / "native/bin/nano")
        != report["native_sha256"]
        or binary_hash(config.native_library()) != report["fusion_sha256"]
    ):
        raise RuntimeError(
            "Measured engine or evaluator changed during qualification"
        )
    sums = {
        b: dict(
            passed=sum(t[b]["passed"] for t in report["trials"]),
            wall_s=sum(t[b]["wall_s"] for t in report["trials"]),
        )
        for b in ("stock", "fused")
    }
    for _, s in sums.items():
        s["correct_per_minute"] = 60 * s["passed"] / s["wall_s"]
    same = all(
        all(
            not a["passed"] or b["passed"]
            for a, b in zip(
                t["stock"]["cases"], t["fused"]["cases"], strict=True
            )
        )
        for t in report["trials"]
    )
    base = sums["stock"]["correct_per_minute"]
    gain = (
        100 * (sums["fused"]["correct_per_minute"] / base - 1) if base else None
    )
    report["combined"] = dict(
        **sums,
        gain_percent=gain,
        preserved_all_baseline_passes=same,
        qualified=same and gain is not None and gain >= 40,
    )
    if args.performance_gate:
        checks = gate.evaluate(
            report, json.loads(gate.PEERS.read_text()), gate.source_digest()
        )
        report["acceptance"] = dict(
            qualified=not any(row["failures"] for row in checks), cohorts=checks
        )
        report["combined"]["qualified"] = report["acceptance"]["qualified"]
    save()
    print(json.dumps(report["combined"], indent=2))
    if args.performance_gate and not args.record_study:
        raise SystemExit(gate.main(["--evidence", str(args.output)]))


if __name__ == "__main__":
    main()
