"""Measure weight alignment, startup and full Qwen/DFlash state on the reference Mac."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from perf_journal import save
from profile_m2_agent_kernels import score
from profile_m2_tool_decode import token_hash

from evoninfer import config, hardware, memory, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def inventory(target):
    """Count the exact tensor bytes eligible for one replacement Metal buffer per shard."""
    shards = {}
    for p in sorted(target.glob("*.safetensors")):
        with p.open("rb") as f:
            start = 8 + int.from_bytes(f.read(8), "little")
            tensors = json.loads(f.read(start - 8))
        entries = [
            v["data_offsets"] for k, v in tensors.items() if k != "__metadata__"
        ]
        shards[p.name] = dict(
            tensors=len(entries),
            misaligned=sum((start + lo) % 16 != 0 for lo, _ in entries),
            logical_bytes=sum(hi - lo for lo, hi in entries),
        )
    return shards


def verify_models(target, draft):
    """Stream both installed weight catalogs and verify every digest before timing."""
    for base, label in ((target, "MLX Q4"), (draft, "DFlash2")):
        for entry in model_files.catalog()[label]["files"]:
            model_files.verify_file(base / entry["path"], entry, lambda: None)


def worker_environment(temp, bundle):
    """Pin the worker settings shared by the projection and replay experiments."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_", "EVON_M2_")
        )
    }
    env.update(
        EVONINFER_HOME=temp,
        EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
        EVONINFER_QWEN4_M2MAX_BUNDLE=str(bundle),
        EVONINFER_METAL_LIMIT_MIB="65536",
        NANO_FUSED_RUNTIME="1",
        NANO_DFLASH_DCUT="0",
        NANO_SESSION_SLOTS="1",
        EVON_M2_EIGHT_PATH="vector",
        EVON_M2_BOUNDED_SHORT="1",
    )
    return env


def probe(
    cmd,
    env,
    path,
    ids,
    source,
    mode,
    record,
    write,
    *,
    cold_start=False,
    on_scores=None,
    after_phases=None,
):
    """Retain partial first-response diagnostics and every complete reference state."""
    started = time.monotonic()
    with NativeSession(
        cmd,
        timeout=240,
        popen=partial(
            subprocess.Popen, env={**env, "EVON_M2_SHARD_LAYOUT": mode}
        ),
    ) as worker:
        try:
            since = started
            reference = source["cases"][0]
            phases = [
                ("first_response", 0, ids[:64], None),
                ("cold", 0, ids[:2048], source["origin"][0]),
                ("cold_remainder", 2048, ids[2048:3237], source["origin"][1]),
                ("suffix", 3237, ids[3237:], reference["initial"]),
                ("following", len(ids), None, reference["following"]),
            ]
            if cold_start:
                phases = phases[1:]
            selected = None
            for seq, (phase, start, tokens, expected) in enumerate(phases, 1):
                if tokens is None:
                    tokens = [selected]
                snap = path / (
                    "root.kv" if phase == "cold_remainder" else "last.kv"
                )
                options = {"reset": True} if start == 0 else {}
                if phase == "suffix":
                    options["kv_in"] = str(path / "root.kv")
                if expected:
                    options.update(kv_out=str(snap), kv_dtype="f32")
                before = time.monotonic() if seq > 1 else since
                reply = worker.request(
                    dict(
                        id=seq,
                        tokens=tokens,
                        max_tokens=0,
                        verify_cap=1,
                        return_logits=True,
                        **options,
                    )
                )
                row = dict(
                    phase=phase,
                    rows=len(tokens),
                    input_sha256=token_hash(tokens),
                    wall_s=time.monotonic() - before,
                    physical_bytes=memory.footprint(worker.process.pid),
                    pressure=memory.pressure(),
                )
                record["requests"].append(row)
                row.update(
                    {
                        k: v
                        for k, v in reply.items()
                        if k.startswith(
                            ("layout_", "alignment_", "short_expert_")
                        )
                        or k
                        in (
                            "metal_allocated_bytes",
                            "kv_allocated_bytes",
                            "prefill_forwards",
                            "wide_cold_calls",
                            "row_pair_calls",
                            "affine_pair_calls",
                            "sampled_q4_groups",
                            "qwen4_m2max_archive_hits",
                            "qwen4_m2max_archive_misses",
                            "qwen4_m2max_embedded",
                        )
                    }
                )
                if "prefill_usage_before" in reply:
                    row.update(
                        gpu_s=reply["prefill_gpu_seconds"],
                        disk_read_bytes=reply["prefill_usage_after"][
                            "disk_read_bytes"
                        ]
                        - reply["prefill_usage_before"]["disk_read_bytes"],
                    )
                write()
                values = score(reply, start, start + len(tokens))
                selected = values["selected"]
                row.update(values)
                if on_scores is not None:
                    on_scores(row, reply["prefill_logits"])
                if expected:
                    actual = dict(
                        scores=values["scores_sha256"],
                        selected=selected,
                        target=digest(snap),
                        draft=digest(Path(str(snap) + ".df2")),
                        position=start + len(tokens),
                    )
                    row.update(
                        actual=actual, matches_reference=actual == expected
                    )
                write()
            if after_phases:
                after_phases(worker)
        except Exception as error:
            record["error"] = type(error).__name__ + ": " + str(error)[:180]
            if worker.process.poll() is not None:
                worker.stderr.seek(0)
                log = worker.stderr.read()
                record["stderr_sha256"] = hashlib.sha256(log).hexdigest()
                record["native_errors"] = re.findall(
                    r"error: ([A-Za-z0-9_]+)", log.decode(errors="replace")
                )
            write()
            raise


def main():
    """Use an untimed byte audit and opposite process orders with identical weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--files",
        action="store_true",
        help="Verify and measure read-only aligned shard mappings",
    )
    parser.add_argument(
        "--selective",
        action="store_true",
        help="Keep sparse n-gram and vision tables mapped from the canonical files",
    )
    parser.add_argument(
        "--wide-cold",
        action="store_true",
        help="Compare 64- and 128-row Q4 projection tiles with ordinary weights",
    )
    args = parser.parse_args()
    if sum((args.selective, args.files, args.wide_cold)) > 1:
        parser.error("Choose one native experiment")
    source, _ = reviewed(args.source)
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    bundle = build / "bundle"
    binary = build / "native/bin/nano"
    target, draft = config.model_path("target"), config.model_path("draft")
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    report = dict(
        hardware=hardware.identity(),
        worker_sha256=digest(binary),
        bundle_files=files,
        weights=inventory(target),
        reference_sha256=digest(args.source),
        workers=[],
    )
    source_case = source["cases"][0]
    ids, fingerprint = native_input(1208, source_case["index"])
    if args.wide_cold:
        kernel = "mk_evon_m2_q4_shared_128x32"
        if (
            files["coefficients.metal"]
            != source["bundle_files"]["coefficients.metal"]
            or kernel not in (bundle / "kernels.txt").read_text().splitlines()
        ):
            raise ValueError(
                "The wide Q4 archive or embedded coefficients changed"
            )
    if (
        (not args.wide_cold and files != source["bundle_files"])
        or report["hardware"] != source["hardware"]
        or len(ids) != 3268
        or fingerprint != source_case["input_sha256"]
        or token_hash(ids[3237:]) != source_case["suffix_sha256"]
    ):
        raise ValueError("Frozen case, hardware or archive changed")
    report.update(input_sha256=fingerprint, tokens_sha256=token_hash(ids))

    def write():
        save(args.output, report)

    write()
    cmd = native_command(
        binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        verify_models(target, draft)
        env = worker_environment(temp, bundle)
        modes = ("audit", "0", "1", "1", "0")
        if args.selective:
            env["EVON_M2_SELECTIVE_SHARDS"] = "1"
        if args.wide_cold:
            modes = ("64", "128", "128", "64")
        if args.files:
            from experiments.aligned_shards import prepare

            cache = Path(temp) / "weights"
            env["EVON_M2_LAYOUT_FILES"] = str(cache)
            report["prepared"] = prepare(target, cache, report["weights"])
            write()
            modes = ("0", "1", "1", "0")
        for index, mode in enumerate(modes):
            if args.wide_cold:
                env["EVON_M2_WIDE_COLD"] = "1" if mode == "128" else "0"
            record = dict(mode=mode, outside_before=sample(), requests=[])
            report["workers"].append(record)
            path = Path(temp) / str(index)
            path.mkdir()
            write()
            try:
                probe(
                    cmd,
                    env,
                    path,
                    ids,
                    source,
                    "0" if args.wide_cold else mode,
                    record,
                    write,
                    cold_start=args.files or args.selective or args.wide_cold,
                )
                if args.wide_cold:
                    for row in record["requests"]:
                        cold = row["phase"] in ("cold", "cold_remainder")
                        if bool(row["sampled_q4_groups"]) != cold or bool(
                            row["wide_cold_calls"]
                        ) != (cold and mode == "128"):
                            raise ValueError(
                                "Unexpected Q4 projection dispatch geometry"
                            )
            finally:
                record["outside_after"] = sample()
                write()
            print("Completed shard layout", mode, flush=True)
        if args.files:
            # The native loader compares every logical byte on *every* open.
            # Corrupt the disposable derived data after all timing has finished.
            name = sorted(report["prepared"])[0]
            damaged = cache / name
            damaged.chmod(0o600)
            with damaged.open("r+b") as stream:
                original = stream.read(1)
                stream.seek(0)
                stream.write(bytes([original[0] ^ 1]))
            result = subprocess.run(
                cmd,
                env={**env, "EVON_M2_SHARD_LAYOUT": "1"},
                capture_output=True,
                input=b'{"id":1,"tokens":[1],"reset":true,"max_tokens":0}\n',
                timeout=150,
            )
            report["corruption_control"] = dict(
                source=name,
                exit_code=result.returncode,
                produced_reply=bool(result.stdout.strip()),
                rejected_byte_mismatch=b"AlignedShardMismatch" in result.stderr,
                stderr_sha256=hashlib.sha256(result.stderr).hexdigest(),
            )
            write()
            if (
                result.returncode == 0
                or result.stdout.strip()
                or b"AlignedShardMismatch" not in result.stderr
            ):
                raise ValueError(
                    "Native worker did not reject a changed logical weight byte"
                )


if __name__ == "__main__":
    main()
