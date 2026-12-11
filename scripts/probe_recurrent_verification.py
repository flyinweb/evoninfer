"""Isolate DFlash2 early cutting on the first four synthetic recurrent tickets."""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
from array import array
from datetime import datetime, timezone
from pathlib import Path

import recurrent_agent
from desktop_download import digest

from evoninfer import benchmark, config, hardware, model_files
from evoninfer.api import create_server
from evoninfer.engine.load import create
from evoninfer.instance import model_lease
from evoninfer.memory import MIB, MemoryGuard, effective_limit, footprint
from evoninfer.store import Store

ROOT = Path(__file__).resolve().parents[1]
ORDER = (1, 0, 0, 1)
SEED = 2610


def utc():
    """Record the UTC time of an observation."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def fingerprint(ids):
    """Hash an ordered sequence of little-endian unsigned 32-bit token IDs."""
    values = array("I", ids)
    if sys.byteorder != "little":
        values.byteswap()
    return hashlib.sha256(values.tobytes()).hexdigest()


def record_requests(pool, rows, first_outputs):
    """Fingerprint synthetic completions and keep the first token sequence in memory."""
    execute = pool.execute

    def capture(request):
        index, plan = request
        result = execute(request)
        if not plan["payload"].get("user", "").startswith("recurrent-"):
            return result
        slot = pool.slots[index]
        ids = plan["ids"]
        if slot.cached_ids[: len(ids)] != ids:
            raise RuntimeError(
                "The native history differs from the prepared input"
            )
        output = slot.cached_ids[len(ids) :]
        if output and output[-1] in slot.eos:
            output = output[:-1]
        usage = result["usage"]
        if len(output) != usage["completion_tokens"]:
            raise RuntimeError("Native history and completion usage disagree")
        reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
        if not rows:
            first_outputs.append((output, reasoning))
        native = result["nanoattention"]
        rows.append(
            dict(
                phase=plan["messages"][-1]["role"],
                prompt_sha256=fingerprint(ids),
                suffix_sha256=fingerprint(plan["suffix"]),
                output_sha256=fingerprint(output),
                output_tokens=len(output),
                reasoning_tokens=reasoning,
                prompt_tokens=len(ids),
                prefix_reused=len(ids) - len(plan["suffix"]),
                reset=plan["reset"],
                proposed=native.get("speculative_proposed", 0),
                accepted=native.get("speculative_accepted", 0),
                history_hint_rounds=native.get("hint_rounds", 0),
            )
        )
        return result

    pool.execute = capture


def measure_arm(home, dcut, limit, weight_bytes, arm, first_outputs):
    """Measure a fresh local worker and release its model even on failure."""
    os.environ.update(EVONINFER_HOME=str(home), NANO_DFLASH_DCUT=str(dcut))
    pool = create(16384, 4096, "low", 8)
    guard = MemoryGuard(pool, limit, 900)
    guard.weight_bytes = weight_bytes
    pool.guard = guard
    rows = arm["requests"] = []
    record_requests(pool, rows, first_outputs)
    server = create_server(
        0, pool, config.api_key(), Store(home / "diagnostic.sqlite3")
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    url = f"http://127.0.0.1:{server.server_port}/v1"
    thread.start()
    try:
        warm = benchmark.measure(url, config.api_key(), SEED + 100, 1, 1, 160)
        arm["warmup_passed"] = warm["passed"]
        arm["warmup_failures"] = [
            c["failure"] for c in warm["cases"] if not c["passed"]
        ]
        result = recurrent_agent.measure(
            url, SEED, 4, "low", hint_width=32, compact=True
        )
        for key in (
            "passed",
            "requested_jobs",
            "cases",
            "output_tokens",
            "elapsed_s",
            "decode_s",
            "phases",
        ):
            arm[key] = result[key]
        if not first_outputs or len(rows) != 8:
            raise RuntimeError("Incomplete two-call diagnostic trace")
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        pool.gate.shutdown()
        guard.close()
        pool.gate.wait_idle(5)
        pool.unload_if_idle()
        pool.close()


def first_difference(left, right):
    """Locate the first divergence without writing generated reasoning."""
    (a, ar), (b, br) = left, right
    if a == b:
        return None
    pos = next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )
    return dict(position=pos + 1, in_both_reasoning=pos < min(ar, br))


def main():
    """Run the declared four arms against verified local checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build", "target", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for key in list(os.environ):
        if key.startswith(("NANO_", "EVONINFER_")):
            del os.environ[key]
    os.environ.update(
        NANO_TARGET_DIR=str(args.target.resolve()),
        NANO_DRAFT_DIR=str(args.draft.resolve()),
        EVONINFER_BUILD=str(args.build.resolve()),
        EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
        EVONINFER_API_KEY=secrets.token_hex(32),
        NANO_PREFIX_FIRST_TOKENS="2048",
        NANO_PREFIX_DISK_MIB="12288",
    )
    device = hardware.identity()
    limit = effective_limit(0, device["ram_bytes"])
    os.environ["EVONINFER_METAL_LIMIT_MIB"] = str(
        (limit - (footprint(os.getpid()) or 0)) // MIB - 256
    )
    worker = digest(args.build / "native/bin/nano")
    record = dict(
        schema=1,
        started_at=utc(),
        status="running",
        question="Does disabling DFlash2 early cutting reproduce the first tool selection across two fresh workers?",
        varied="NANO_DFLASH_DCUT",
        order=list(ORDER),
        seed=SEED,
        tickets_per_arm=4,
        warmup="One two-call JSON ticket per fresh worker and empty private cache, seed 2710, 160 lines. Retain failed warmups and mark their arms separately.",
        protocol="Single client, low effort, temperature zero, two-label report, hint width 32 after the first ticket. Hash complete token IDs in memory on each request. Diagnostic wall time includes tracing.",
        host={k: device[k] for k in ("chip", "gpu_cores", "ram_bytes", "os")},
        worker_sha256=worker,
        fusion_sha256=digest(config.native_library()),
        driver_sha256=digest(Path(__file__)),
        runbook_sha256=digest(ROOT / "scripts/fixtures/recurrent-runbook.txt"),
        frontend_commit=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        revisions={},
        arms=[],
        first_request_comparisons=[],
    )

    def save():
        temporary = args.output.with_suffix(".next")
        temporary.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        temporary.replace(args.output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)
    save()
    try:
        with model_lease(args.target):
            weight_bytes = 0
            for name, path in (
                ("MLX Q4", args.target),
                ("DFlash2", args.draft),
            ):
                manifest = model_files.catalog()[name]
                for entry in manifest["files"]:
                    model_files.verify_file(
                        path / entry["path"], entry, lambda: None
                    )
                    if entry["path"].endswith(".safetensors"):
                        weight_bytes += (path / entry["path"]).stat().st_size
                record["revisions"][name] = manifest["revision"]
            firsts = []
            for dcut in ORDER:
                index = len(record["arms"])
                arm = dict(dcut=dcut, started_at=utc())
                record["arms"].append(arm)
                save()
                first = []
                with tempfile.TemporaryDirectory(prefix="evon-dcut-") as home:
                    measure_arm(
                        Path(home), dcut, limit, weight_bytes, arm, first
                    )
                arm["ended_at"] = utc()
                for prior, previous in enumerate(firsts):
                    row = arm["requests"][0]
                    other = record["arms"][prior]["requests"][0]
                    record["first_request_comparisons"].append(
                        dict(
                            arms=[prior + 1, index + 1],
                            identical_inputs=all(
                                row[k] == other[k]
                                for k in (
                                    "prompt_sha256",
                                    "suffix_sha256",
                                    "reset",
                                )
                            ),
                            first_difference=first_difference(
                                previous, first[0]
                            ),
                        )
                    )
                firsts.append(first[0])
                save()
                print(
                    f"Arm {index + 1}, DCut {dcut}, warmup {arm['warmup_passed']}/1, graded {arm['passed']}/4, {arm['output_tokens']} tokens",
                    flush=True,
                )
        record["status"] = "complete"
    finally:
        if record["status"] == "running":
            record["status"] = "interrupted"
        record["ended_at"] = utc()
        save()


if __name__ == "__main__":
    main()
