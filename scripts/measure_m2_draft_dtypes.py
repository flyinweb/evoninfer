"""Compare BF16, Q8 and Q4 DFlash proposals on graded four-client development work."""

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

import compare_local
import measure_m2_agent as agent
import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from perf_journal import save
from profile_m2_tool_decode import token_hash
from score_agent_trials import pool_trials

from evoninfer import config, hardware, model_files

MODES = {"bf16": 0, "q8": 1, "q4": 2}


def instrument():
    """Attach draft format, activity and actual committed IDs to their API request."""
    from experiments import verified_argument

    from evoninfer.engine.sessions import ConversationPool
    from evoninfer.telemetry import ACTIVE

    verified_argument.install()
    original = ConversationPool.observe_native
    output = Path(os.environ["EVONINFER_HOME"]) / "draft-frames.jsonl"

    def observe(self, result):
        original(self, result)
        active = ACTIVE.get()
        if not active or "tokens" not in result:
            return
        fields = (
            "draft_quant_mode",
            "draft_quant_bytes",
            "draft_quant_projection_calls",
            "qwen4_m2max_embedded",
            "qwen4_m2max_archive_hits",
            "qwen4_m2max_archive_misses",
            "metal_allocated_bytes",
            "prefill_seconds",
            "decode_seconds",
            "draft_gpu_seconds",
            "verify_gpu_seconds",
            "speculative_batches",
            "speculative_proposed",
            "speculative_accepted",
            "hint_accepted",
            "hint_rounds",
            "resident_slots",
        )
        row = {key: result[key] for key in fields}
        row.update(
            request_id=active.data["id"],
            output_tokens=len(result["tokens"]),
            output_sha256=token_hash(result["tokens"]),
        )
        with output.open("a") as stream:
            print(json.dumps(row), file=stream)

    ConversationPool.observe_native = observe


def server(command, env, log):
    """Change only the draft projection format after verifying the BF16 source weights."""
    profile = command[3]
    if command[2] != "--serve" or profile not in MODES:
        raise ValueError("Unknown draft experiment worker")
    cleaned = {k: v for k, v in env.items() if not k.startswith("EVON_M2_")}
    return compare_local.server(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--serve",
            *command[4:],
        ],
        dict(
            cleaned,
            NANO_DFLASH_QUANT=profile,
            EVON_M2_BOUNDED_SHORT="1",
            EVON_M2_EIGHT_PATH="vector",
        ),
        log,
    )


def validate(arm):
    """Verify that every completed generation used its measured, compiled draft."""
    requests = [
        r["id"]
        for case in arm["trial"]["cases"]
        for r in case["requests"]
        if r.get("usage") and r.get("traced")
    ]
    frames = [r for r in arm["frames"] if r["request_id"] in requests]
    generated = [r for r in frames if r["output_tokens"]]
    if (
        not requests
        or len(set(requests)) != len(requests)
        or {r["request_id"] for r in frames} != set(requests)
    ):
        raise ValueError(
            "A completed Agent request lacks native trace evidence"
        )
    quant = MODES[arm["profile"]]
    if not generated or any(
        r["draft_quant_mode"] != quant
        or bool(r["draft_quant_bytes"]) != bool(quant)
        or r["qwen4_m2max_embedded"] != 1
        or r["qwen4_m2max_archive_misses"]
        or r["qwen4_m2max_archive_hits"] <= 0
        for r in generated
    ):
        raise ValueError(
            "Measured worker did not use the expected draft or archive"
        )
    calls = sum(r["draft_quant_projection_calls"] for r in frames)
    if bool(calls) != bool(quant):
        raise ValueError("Missing or unexpected quantized draft dispatches")
    arm["activity"] = dict(
        frames=len(frames),
        requests=len(set(requests)),
        quant_calls=calls,
        **{
            k: sum(r[k] for r in frames)
            for k in (
                "speculative_batches",
                "speculative_proposed",
                "speculative_accepted",
                "hint_accepted",
                "prefill_seconds",
                "decode_seconds",
            )
        },
    )


def main():
    """Grade the two development seeds in opposite draft precision orders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, _ = reviewed(args.source)
    frozen = json.loads(agent.CONTROL.read_bytes())
    build = Path(os.environ["EVON_DTYPE_BUILD"]).resolve()
    bundle = build / "bundle"
    archive = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    host = hardware.identity()
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        host != source["hardware"]
        or host != frozen["hardware"]
        or fusion != frozen["fusion_sha256"]
        or (
            archive["coefficients.metal"]
            != source["bundle_files"]["coefficients.metal"]
        )
    ):
        raise ValueError(
            "Hardware, fusion library or original BF16 coefficients differ"
        )
    for role, label in (("target", "MLX Q4"), ("draft", "DFlash2")):
        for entry in model_files.catalog()[label]["files"]:
            model_files.verify_file(
                config.model_path(role) / entry["path"], entry, lambda: None
            )
    report = dict(
        hardware=host,
        source_sha256=gate.source_digest(),
        native_sha256=digest(build / "native/bin/nano"),
        fusion_sha256=fusion,
        bundle_files=archive,
        format_reference=digest(args.source),
        timing_mode="loaded-development-screen",
        protocol=gate.PROTOCOL,
        arms=[],
    )

    def checkpoint():
        save(args.output, report)

    checkpoint()
    agent.server = server
    key = secrets.token_urlsafe(32)
    seeds = gate.GROUPS["development"][:2]
    for seed, order in zip(
        seeds, (("bf16", "q8", "q4"), ("q4", "q8", "bf16")), strict=True
    ):
        for name in order:
            arm = dict(
                seed=seed, profile=name, warmup_passed=None, outside_cpu={}
            )
            report["arms"].append(arm)
            checkpoint()
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp)
                try:
                    agent.run_seed(
                        name,
                        seed,
                        home,
                        build,
                        bundle,
                        key,
                        arm,
                        checkpoint,
                        timed_cpu=True,
                        record_contended=True,
                    )
                except Exception as error:
                    arm["error"] = type(error).__name__
                finally:
                    frames = home / "draft-frames.jsonl"
                    arm["frames"] = (
                        [json.loads(s) for s in frames.read_text().splitlines()]
                        if frames.is_file()
                        else []
                    )
                    log = home / "service.log"
                    if log.is_file():
                        log_bytes = log.read_bytes()
                        arm["service_log_sha256"] = hashlib.sha256(
                            log_bytes
                        ).hexdigest()
                        arm["native_errors"] = sorted(
                            set(
                                re.findall(
                                    r"(?:error: |Session failed: )([A-Za-z0-9_]+)",
                                    log_bytes.decode(errors="replace"),
                                )
                            )
                        )
                    checkpoint()
            if "trial" in arm:
                try:
                    validate(arm)
                except ValueError as error:
                    arm["error"] = str(error)
                checkpoint()
    if any("error" in arm for arm in report["arms"]):
        raise ValueError(
            "One or more draft-format arms did not complete or prove their active path"
        )
    reference = dict(trials=[t for t in frozen["trials"] if t["seed"] in seeds])
    report["development_screen"] = {
        name: pool_trials(
            [a["trial"] for a in report["arms"] if a["profile"] == name],
            reference,
        )
        for name in MODES
    }
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        from evoninfer.cli import main as cli

        instrument()
        raise SystemExit(cli(sys.argv[2:]))
    main()
