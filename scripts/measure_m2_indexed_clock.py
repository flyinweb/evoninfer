"""Time two adjacent cold-prefill implementations on the same native Metal clock."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from array import array
from functools import partial
from pathlib import Path

from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def capture(native, ids, seq, enabled, oracle, policy):
    """Validate an uncached request and capture its native and GPU intervals."""
    before = sample()
    option = {
        "indexed": "m2_indexed_prefill",
        "routed": "m2_routed_grid",
        "static-shared": "m2_static_shared",
        "shared-four": "m2_shared_four",
    }[policy]
    reply = native.request(
        dict(
            id=seq,
            tokens=ids,
            max_tokens=1,
            reset=True,
            verify_cap=1,
            return_logits=True,
            **{option: enabled},
        )
    )
    scores = array("f", reply["prefill_logits"])
    row = dict(
        indexed=enabled and policy == "indexed",
        length=len(ids),
        wall_s=reply["prefill_seconds"],
        gpu_s=reply["prefill_gpu_seconds"],
        output_id=reply["tokens"],
        scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
        dispatches=reply["dispatches"],
        staging_bytes=reply["indexed_gather_bytes"],
        archive_misses=reply["qwen4_m2max_archive_misses"],
        outside_before=before,
        outside_after=sample(),
    )
    row["valid"] = (
        row["archive_misses"] == 0
        and reply["qwen4_m2max_embedded"] == 1
        and row["gpu_s"] > 0
        and row["wall_s"] > 0
        and len(scores) == 248320
        and row["scores_sha256"] == oracle["logits_sha256"]
        and row["output_id"] == [oracle["output_id"]]
        and reply["reused_prefix_tokens"] == 0
        and reply["prefill_tokens"] == len(ids)
        and (row["staging_bytes"] > 0) == (row["indexed"] and len(ids) >= 512)
    )
    if policy in {"static-shared", "shared-four"}:
        counter = (
            "static_shared" if policy == "static-shared" else "shared_four"
        )
        row[counter] = enabled
        row[counter + "_calls"] = reply[counter + "_calls"]
        row["valid"] &= (row[counter + "_calls"] > 0) == (
            enabled and len(ids) > 128
        )
    if policy == "routed":
        gates = reply["routed_gate_calls"]
        down = reply["routed_down_calls"]
        bounded = reply["routed_bounded_tiles"]
        actual = reply["routed_actual_tiles"]
        row.update(
            routed_grid=enabled,
            gate_calls=gates,
            down_calls=down,
            bounded_tiles=bounded,
            actual_tiles=actual,
        )
        if enabled and len(ids) >= 512:
            row["valid"] &= gates == down and gates > 0 and 0 < actual < bounded
        else:
            row["valid"] &= (gates, down, bounded, actual) == (0, 0, 0, 0)
    return row


def main():
    """Run opposite within-process orders with fresh workers and identical weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--routed-grid",
        dest="policy",
        action="store_const",
        const="routed",
        help="Keep the gathered input and size the Q4 grid on the GPU",
    )
    modes.add_argument(
        "--static-shared",
        dest="policy",
        action="store_const",
        const="static-shared",
        help="Use the M2 shared Q4 projection with K fixed at 2048",
    )
    modes.add_argument(
        "--shared-four",
        dest="policy",
        action="store_const",
        const="shared-four",
        help="Measure the native four-SIMD-group shared projection on M2 Max",
    )
    parser.set_defaults(policy="indexed")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    control = json.loads(args.control.read_bytes())
    ids, case = native_input()
    if (
        hardware.identity() != control["hardware"]
        or case != control["ticket_sha256"]
        or hashlib.sha256(array("I", ids).tobytes()).hexdigest()
        != control["native_input_sha256"]
    ):
        raise ValueError("The reference Mac or input changed")
    first = control["arms"][0]
    oracle = {row["length"]: row for row in (first["warmup"], *first["cases"])}
    target, draft = config.model_path("target"), config.model_path("draft")
    for role, path in (("MLX Q4", target), ("DFlash2", draft)):
        for entry in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    variable = {
        "indexed": "EVON_INDEXED_CLOCK_BUILD",
        "routed": "EVON_ROUTED_GRID_BUILD",
        "static-shared": "EVON_STATIC_SHARED_BUILD",
        "shared-four": "EVON_SHARED_FOUR_BUILD",
    }[args.policy]
    build = Path(os.environ[variable]).resolve()
    preset = config.DATA / "qwen4.json"
    if digest(preset) != first["preset_sha256"]:
        raise ValueError("The preset changed")
    command = native_command(
        build / "native/bin/nano", target, 16384, knobs=preset, draft=draft
    )
    report = dict(
        hardware=hardware.identity(),
        native_sha256=digest(build / "native/bin/nano"),
        bundle_files={
            p.name: digest(p)
            for p in (build / "bundle").iterdir()
            if p.is_file()
        },
        control_sha256=digest(args.control),
        arms=[],
    )
    save(args.output, report)
    with model_lease(target):
        for reverse in (False, True):
            arm = dict(reverse=reverse, cases=[])
            report["arms"].append(arm)
            with tempfile.TemporaryDirectory() as home:
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(
                        ("EVONINFER_", "NANO_", "NANOATTENTION_", "FLINT_")
                    )
                }
                env.update(
                    EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
                    EVONINFER_HOME=home,
                    EVONINFER_QWEN4_M2MAX_BUNDLE=str(build / "bundle"),
                    NANO_FUSED_RUNTIME="1",
                    NANO_DFLASH_DCUT="0",
                    NANO_SESSION_SLOTS="1",
                    NANO_PREFIX_CACHE="0",
                )
                with NativeSession(
                    command,
                    timeout=180,
                    popen=partial(subprocess.Popen, env=env),
                ) as native:
                    arm["warmup"] = capture(
                        native,
                        ids[:128],
                        1,
                        False,
                        oracle[128],
                        args.policy,
                    )
                    save(args.output, report)
                    if not arm["warmup"]["valid"]:
                        raise ValueError("The common warmup failed")
                    seq = 1
                    for length in (512, 2048, 3268):
                        for enabled in (
                            reverse,
                            not reverse,
                            not reverse,
                            reverse,
                        ):
                            seq += 1
                            row = capture(
                                native,
                                ids[:length],
                                seq,
                                enabled,
                                oracle[length],
                                args.policy,
                            )
                            arm["cases"].append(row)
                            save(args.output, report)
                            if not row["valid"]:
                                raise ValueError(
                                    "Invalid native interval, branch, or score"
                                )
                    print(
                        "Completed adjacent Metal timing", reverse, flush=True
                    )


if __name__ == "__main__":
    main()
