"""Compare full-model prefill latency and every output logit on the reference Mac."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from array import array
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from desktop_download import digest
from experiments.host_load import monitor
from perf_journal import save

from evoninfer import benchmark, config, hardware, model_files
from evoninfer.engine.load import create
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command

ROOT = Path(__file__).resolve().parents[1]
ORDER = (
    "control",
    "register",
    "large-chunk",
    "large-chunk",
    "register",
    "control",
)


def native_input(seed=1208, index=0):
    """Use the exact production serialization of a frozen CI ticket."""
    messages, tools, _, _, _, fingerprint = benchmark.ticket_case(
        seed, index, 160
    )
    pool = create(16384, 4096, "off", 8)
    try:
        _, plan = pool.prepare(
            dict(
                model=config.MODEL,
                user="m2-prefill-trial",
                messages=messages,
                tools=tools,
                temperature=0,
                reasoning_effort="off",
                max_completion_tokens=256,
            )
        )
        ids = plan["ids"]
    finally:
        pool.gate.shutdown()
        pool.close()
    return ids, fingerprint


def measure_request(worker, ids, seq, references=None):
    """Hash the complete vocabulary after a fresh, uncached prefill."""
    reply = worker.request(
        dict(
            id=seq,
            tokens=ids,
            max_tokens=1,
            reset=True,
            verify_cap=1,
            return_logits=True,
        )
    )
    logits = array("f", reply["prefill_logits"])
    if (
        len(logits) != 248320
        or not all(map(math.isfinite, logits))
        or reply["prefill_tokens"] != len(ids)
        or reply["reused_prefix_tokens"] != 0
        or len(reply["tokens"]) != 1
        or not 0 < reply["prefill_seconds"] < 600
    ):
        raise ValueError(
            "Incomplete cold prefill, verdict or full-vocabulary readback"
        )
    row = dict(
        length=len(ids),
        prefill_s=reply["prefill_seconds"],
        output_id=reply["tokens"][0],
        logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest(),
        archive_hits=reply["qwen4_m2max_archive_hits"],
        archive_misses=reply["qwen4_m2max_archive_misses"],
        embedded=reply["qwen4_m2max_embedded"],
        indexed_gather_bytes=reply.get("indexed_gather_bytes", 0),
        dispatches=reply["dispatches"],
    )
    if references is not None:
        reference = references.setdefault(len(ids), logits)
        changed = 0
        max_error = 0.0
        squared_error = 0.0
        for actual, expected in zip(logits, reference, strict=True):
            difference = abs(actual - expected)
            changed += actual != expected
            max_error = max(max_error, difference)
            squared_error += difference * difference
        row.update(
            changed_scores=changed,
            max_abs=max_error,
            rms=math.sqrt(squared_error / len(logits)),
            reference_score_gap=max(reference) - reference[row["output_id"]],
        )
    return row


def main():
    """Run both alternatives and the frozen control with independent workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--tiles",
        action="store_true",
        help="Compare packed and half-precision SIMD tiles",
    )
    parser.add_argument(
        "--indexed",
        action="store_true",
        help="Measure direct expert inputs from the activation arena",
    )
    args = parser.parse_args()
    base = Path(os.environ["EVON_BASE_BUILD"]).resolve()
    if args.indexed:
        alternatives = {
            "indexed": Path(os.environ["EVON_INDEXED_BUILD"]).resolve()
        }
        order = ("control", "indexed", "indexed", "control")
    elif args.tiles:
        alternatives = {
            name: Path(os.environ[f"EVON_{name.upper()}_BUILD"]).resolve()
            for name in ("packed", "half")
        }
        order = ("control", "packed", "half", "half", "packed", "control")
    else:
        alternatives = {
            "register": Path(os.environ["EVON_GATE_BUILD"]).resolve()
        }
        order = ORDER
    bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    target, draft = config.model_path("target"), config.model_path("draft")
    host = hardware.identity()
    if (host["chip"], host["gpu_cores"], host["ram_bytes"]) != (
        "Apple M2 Max",
        38,
        96 << 30,
    ):
        raise ValueError("Expected the reference 38-core M2 Max with 96 GiB")
    control = json.loads(
        (
            ROOT / "docs/evidence/m2max-candidate-release-source-timing.json"
        ).read_bytes()
    )
    if (
        digest(base / "native/bin/nano") != control["native_sha256"]
        or {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
        != control["bundle_files"]
    ):
        raise ValueError(
            "Reference worker or specialization differs from the frozen source baseline"
        )
    receipt = dict(hardware=host, order=order, arms=[])
    save(args.output, receipt)
    with model_lease(target), tempfile.TemporaryDirectory() as directory:
        for role, path in (("MLX Q4", target), ("DFlash2", draft)):
            lock = model_files.catalog()[role]
            for entry in lock["files"]:
                model_files.verify_file(
                    path / entry["path"], entry, lambda: None
                )
        # Resolve model installation before isolating the request state directory.
        os.environ.update(
            EVONINFER_HOME=directory,
            EVONINFER_BUILD=str(base),
            NANO_TARGET_DIR=str(target),
            NANO_DRAFT_DIR=str(draft),
        )
        ids, case_id = native_input()
        if (
            case_id != control["trials"][0]["fused"]["cases"][0]["input_sha256"]
            or len(ids) != 3268
        ):
            raise ValueError("Frozen CI ticket or serialized prompt changed")
        receipt.update(
            ticket_sha256=case_id,
            native_input_sha256=hashlib.sha256(
                array("I", ids).tobytes()
            ).hexdigest(),
        )
        ordinary = config.DATA / "qwen4.json"
        large = Path(directory) / "qwen4-4096.json"
        large.write_text(
            json.dumps(dict(json.loads(ordinary.read_bytes()), batch=4096))
        )
        references = {} if args.tiles or args.indexed else None
        for index, name in enumerate(order):
            build = alternatives.get(name, base)
            archive = build / "bundle" if name in alternatives else bundle
            preset = large if name == "large-chunk" else ordinary
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(
                    ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_")
                )
            }
            env.update(
                EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
                EVONINFER_HOME=str(Path(directory) / str(index)),
                EVONINFER_QWEN4_M2MAX_BUNDLE=str(archive),
                NANO_FUSED_RUNTIME="1",
                NANO_DFLASH_DCUT="0",
                NANO_SESSION_SLOTS="1",
                NANO_PREFIX_CACHE="0",
            )
            cmd = native_command(
                build / "native/bin/nano",
                target,
                16384,
                knobs=preset,
                draft=draft,
            )
            arm = dict(
                name=name,
                preset_sha256=digest(preset),
                binary_sha256=digest(build / "native/bin/nano"),
                cases=[],
            )
            receipt["arms"].append(arm)
            save(args.output, receipt)
            try:
                cpu = (
                    monitor(arm.setdefault("outside_cpu", {}))
                    if args.indexed
                    else nullcontext()
                )
                with (
                    cpu,
                    NativeSession(
                        cmd,
                        timeout=180,
                        popen=partial(subprocess.Popen, env=env),
                    ) as worker,
                ):
                    arm["warmup"] = measure_request(
                        worker, ids[:128], 1, references
                    )
                    save(args.output, receipt)
                    for seq, length in enumerate(
                        (31, 511, 512, 2048, len(ids)), 2
                    ):
                        row = measure_request(
                            worker, ids[:length], seq, references
                        )
                        arm["cases"].append(row)
                        save(args.output, receipt)
                    print(
                        name,
                        [round(r["prefill_s"], 4) for r in arm["cases"]],
                        flush=True,
                    )
                save(args.output, receipt)
            except Exception as exc:
                arm["error"] = f"{type(exc).__name__}: {exc}"
                save(args.output, receipt)
                raise


if __name__ == "__main__":
    main()
