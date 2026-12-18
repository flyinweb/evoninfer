"""Measure native expert occupancy separately from paired 32K API timing."""

import os
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS
from check_agent_32k import require, validate_arm, validate_case
from perf_journal import ROOT, save, sha

from evoninfer import config, hardware, memory, paged_model

BASE = ROOT / ".build/reader/libexec/llama"
MODULE = "libggml-metal.so"
RECORD = struct.Struct("<260I")


def directory(variant):
    """Resolve a private reader with the same libraries except for Metal."""
    require(variant in ("base", "trace", "scatter", "tail"), "Unknown module")
    return (
        BASE if variant == "base" else ROOT / ".build/thin" / variant / "llama"
    )


def histogram(raw):
    """Reject partial buffers. Discard expert identities and keep counts only."""
    require(raw and len(raw) % RECORD.size == 0, "Missing or partial histogram")
    groups = {}
    for tokens, routes, width, kind, *rows in RECORD.iter_unpack(raw):
        require(
            tokens >= 128 and routes == 8 and sum(rows) == tokens * routes,
            "Incomplete route map",
        )
        key = f"{tokens}/{width}/{kind}"
        groups.setdefault(key, Counter()).update(rows)
    return {
        key: dict(sorted(counts.items()))
        for key, counts in sorted(groups.items())
    }


def verify(folder, width):
    """Match the loaded Metal module and launch parameters to this worker."""
    rows = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,comm="], text=True
    ).splitlines()
    processes = [line.split(None, 2) for line in rows if line.strip()]
    children = {
        pid for pid, parent, _ in processes if parent == str(os.getpid())
    }
    (pid,) = [
        pid
        for pid, parent, cmd in processes
        if parent in children and cmd.endswith("/llama-server")
    ]
    args = subprocess.check_output(
        ["ps", "-ww", "-p", pid, "-o", "command="], text=True
    ).split()
    for flag, value in (
        ("--batch-size", max(512, width)),
        ("--ubatch-size", width),
        ("--ctx-size", 32768),
        ("--ctx-checkpoints", 2),
    ):
        require(
            args[args.index(flag) + 1] == str(value), "Wrong reader arguments"
        )
    files = subprocess.check_output(
        ["/usr/sbin/lsof", "-nP", "-p", pid, "-Fn"], text=True
    ).splitlines()
    require(
        "n" + str(folder / MODULE) in files, "Expected the selected Metal image"
    )
    for path in BASE.iterdir():
        if path.name != MODULE and path.is_file():
            require(
                sha(path) == sha(folder / path.name),
                "Mismatched reader dependency",
            )
    return sha(folder / MODULE)


def run_arm(arm, persist, host):
    """Keep cold inputs independent. Never use tracing for the comparison."""
    tier, variant, width = arm["tier"], arm["variant"], arm["width"]
    with tempfile.TemporaryDirectory() as temp:
        trace = Path(temp) / "rows"
        with (
            patch.object(study, "__file__", __file__),
            patch.dict(
                os.environ,
                STUDY_METAL=variant,
                STUDY_WIDTH=str(width),
                EVON_THIN_TRACE=str(trace) if variant == "trace" else "",
            ),
            study.server(tier, False, arm) as client,
        ):
            arm["module_sha256"] = verify(directory(variant), width)
            for kind in ("agent",) if variant == "trace" else KINDS:
                start = trace.stat().st_size if trace.exists() else 0
                case = dict(kind=kind, passed=False, calls=[])
                arm["cases"].append(case)
                persist()
                try:
                    study.run_case(client, case, persist)
                    validate_case(case)
                    require(
                        case["calls"][0]["cached"] == 0, "Expected cold prompt"
                    )
                    if variant == "trace":
                        case["histogram"] = histogram(
                            trace.read_bytes()[start:]
                        )
                except Exception as exc:
                    case.update(passed=False, error=str(exc)[:180])
                arm["guard"] = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                persist()
                print(
                    variant,
                    tier,
                    width,
                    kind,
                    case["passed"],
                    case.get("error", ""),
                    [c.get("prefill_s") for c in case["calls"]],
                    flush=True,
                )
                require(
                    not arm["guard"]["blocked"] and memory.pressure() == 1,
                    "Memory pressure",
                )
            if variant != "trace":
                validate_arm(arm, host)


def main(output, variant, order):
    """Start a clean server for every variant and memory budget."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30),
        "Expected reference host",
    )
    data = dict(schema="evoninfer.thin.v1", host=host, arms=[])

    def persist():
        save(output, data)

    reverse = (variant, order) == ("base", "reverse")
    require(
        reverse or variant in ("trace", "scatter", "tail"), "Unknown experiment"
    )
    require(reverse or order in ("ab", "ba", "wide"), "Unknown order")
    profiles = ((16, 512), (32, 256), (16, 2048))
    if order == "wide":
        require(variant == "tail", "Only the tail study screens wider IQ2")
        profiles = (*profiles, (32, 2048))
    if reverse:
        profiles = ((32, 2048), (32, 256))
    for tier, width in profiles:
        variants = (variant, "base") if order != "ab" else ("base", variant)
        if variant == "trace":
            variants = ("trace",)
        if reverse or (tier, width) == (32, 2048):
            variants = ("base",)
        for v in variants:
            arm = dict(
                tier=tier,
                control=v == "base",
                width=width,
                variant=v,
                simulated_ram=True,
                experimental_window=True,
                cases=[],
            )
            data["arms"].append(arm)
            persist()
            try:
                require(memory.pressure() == 1, "Pressure before launch")
                run_arm(arm, persist, host)
            except Exception as exc:
                arm["error"] = str(exc)[:180]
                print("Error", v, tier, arm["error"], flush=True)
            persist()
            if (
                "error" in arm
                or memory.pressure() != 1
                or arm.get("guard", {}).get("blocked")
            ):
                return


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        root = directory(os.environ["STUDY_METAL"])
        tier = int(sys.argv[2])
        width = int(os.environ["STUDY_WIDTH"])
        mode = {
            (32, 256): paged_model.IQ2_MODE,
            (32, 2048): paged_model.IQ2_MODE,
            (16, 2048): paged_model.COLD_MODE,
            (16, 512): None,
        }[tier, width]
        if mode:
            sys.argv.extend(["--gguf-prefill", mode])
        # The experimental IQ2 batch belongs to this subprocess only.
        overrides = {mode: width} if mode == paged_model.IQ2_MODE else {}
        with (
            patch.dict(paged_model.LONG_BATCHES, overrides),
            patch.object(config, "paged_dir", lambda build: root),
        ):
            raise SystemExit(study.worker())
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
