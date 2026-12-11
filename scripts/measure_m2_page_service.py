"""Measure selective weight pages on all four-client CI work orders on the M2 Max."""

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
from check_m2_uplift import reviewed
from desktop_download import digest
from perf_journal import save
from profile_m2_tool_decode import token_hash

from evoninfer import config, hardware, memory, model_files

LAYOUT_KEYS = (
    "layout_shards",
    "layout_tensors",
    "layout_file_views",
    "layout_file_bytes",
    "layout_file_logical",
    "layout_copied_bytes",
    "alignment_moe_bytes",
    "alignment_linear_bytes",
)
NATIVE_KEYS = (
    "resident_slots",
    "metal_allocated_bytes",
    "qwen4_m2max_archive_hits",
    "qwen4_m2max_archive_misses",
    "qwen4_m2max_embedded",
    "prefill_seconds",
    "decode_seconds",
    "static_prefix_reused",
)


def instrument():
    """Read the allocation and cold-prefix evidence from the same request being graded."""
    from experiments import verified_argument

    from evoninfer.engine.sessions import ConversationPool
    from evoninfer.telemetry import ACTIVE

    verified_argument.install()
    original = ConversationPool.observe_native
    path = Path(os.environ["EVONINFER_HOME"]) / "page-frames.jsonl"

    def observe(self, result):
        original(self, result)
        active = ACTIVE.get()
        if not active or "tokens" not in result:
            return
        row = {key: result[key] for key in (*LAYOUT_KEYS, *NATIVE_KEYS)}
        row.update(
            request_id=active.data["id"],
            output_tokens=len(result["tokens"]),
            output_sha256=token_hash(result["tokens"]),
            physical_bytes=memory.footprint(self.native.process.pid),
        )
        with path.open("a") as stream:
            print(json.dumps(row), file=stream)

    ConversationPool.observe_native = observe


def server(command, env, log):
    """Hold the scheduling and numerical paths fixed, including the physical memory limits."""
    if command[2] != "--serve" or command[3] not in (
        "control",
        "selective-pages",
    ):
        raise ValueError("Unknown page serving experiment")
    clean = {k: v for k, v in env.items() if not k.startswith("EVON_M2_")}
    clean.update(
        EVON_M2_SHARD_LAYOUT="1" if command[3] == "selective-pages" else "0",
        EVON_M2_SELECTIVE_SHARDS="1",
        EVON_M2_EIGHT_PATH="vector",
        EVON_M2_BOUNDED_SHORT="1",
    )
    return compare_local.server(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--serve",
            *command[4:],
        ],
        clean,
        log,
    )


def bind(arm, witness):
    """Reject missing trace IDs, different bindings, or a runtime shader fallback."""
    successes = [
        r for c in arm["trial"]["cases"] for r in c["requests"] if "usage" in r
    ]
    ids = {r["id"] for r in successes}
    measured = [r for r in arm["frames"] if r["request_id"] in ids]
    if (
        not ids
        or len(ids) != len(successes)
        or any(not r.get("traced") for r in successes)
        or ids != {r["request_id"] for r in measured}
    ):
        raise ValueError("A completed API call lacks its native memory witness")
    if any(
        any(r[k] != witness[k] for k in LAYOUT_KEYS)
        or not r["qwen4_m2max_embedded"]
        or not r["qwen4_m2max_archive_hits"]
        or r["qwen4_m2max_archive_misses"]
        or not r["physical_bytes"]
        for r in measured
    ):
        raise ValueError(
            "A measured request used different weights, bindings or pipelines"
        )
    arm["allocation"] = dict(
        requests=len(ids),
        frames=len(measured),
        peak_metal=max(r["metal_allocated_bytes"] for r in measured),
        peak_physical=max(r["physical_bytes"] for r in measured),
        max_resident_slots=max(r["resident_slots"] for r in measured),
        restored_tokens=sum(r["static_prefix_reused"] for r in measured),
    )


def main():
    """Run every development and holdout pair and preserve partial evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    origin, _ = reviewed(args.origin)
    frozen = json.loads(agent.CONTROL.read_bytes())
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    bundle = build / "bundle"
    manifest = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    binary = digest(build / "native/bin/nano")
    host = hardware.identity()
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        host != origin["hardware"]
        or host != frozen["hardware"]
        or binary != origin["worker_sha256"]
        or manifest != origin["bundle_files"]
        or fusion != frozen["fusion_sha256"]
        or len(origin["workers"]) != 5
        or any(
            len(w["requests"]) != 4
            or not all(r["matches_reference"] for r in w["requests"])
            for w in origin["workers"]
        )
    ):
        raise ValueError(
            "Incomplete or mismatched reference hardware, state or executable"
        )
    for role, label in (("target", "MLX Q4"), ("draft", "DFlash2")):
        for entry in model_files.catalog()[label]["files"]:
            model_files.verify_file(
                config.model_path(role) / entry["path"], entry, lambda: None
            )
    refs = {
        p: next(w["requests"][0] for w in origin["workers"] if w["mode"] == m)
        for p, m in (("control", "0"), ("selective-pages", "1"))
    }
    report = dict(
        hardware=host,
        source_sha256=gate.source_digest(),
        native_sha256=binary,
        fusion_sha256=fusion,
        bundle_files=manifest,
        profile="selective-pages",
        timing_mode="loaded-diagnostic",
        origin_sha256=digest(args.origin),
        protocol=gate.PROTOCOL,
        arms=[],
    )

    def checkpoint():
        save(args.output, report)

    checkpoint()
    key = secrets.token_urlsafe(32)
    agent.server = server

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
                path = home / "page-frames.jsonl"
                arm["frames"] = (
                    [json.loads(s) for s in path.read_text().splitlines()]
                    if path.is_file()
                    else []
                )
                log = home / "service.log"
                if log.is_file():
                    arm["service_log_sha256"] = digest(log)
                checkpoint()
            bind(arm, refs[arm["profile"]])
            checkpoint()

    agent.measure_pairs(report, "selective-pages", run, checkpoint, False)
    report["cohorts"] = agent.summarize(
        report["arms"], frozen, "selective-pages"
    )
    checkpoint()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        from evoninfer.cli import main as cli

        instrument()
        raise SystemExit(cli(sys.argv[2:]))
    main()
