"""Compare whole Qwen+DFlash2 short prefills on serial and overlapping private Metal queues."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from functools import partial
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from measure_m2_sparse_attention import PREFIX, observe
from perf_journal import save
from profile_m2_tool_decode import token_hash

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def oracle(worker, path, ids, start, seq, **options):
    """Fingerprint all FP32 scores and the complete target and draft cartridges."""
    row = observe(
        worker, start, ids, seq, kv_out=str(path), kv_dtype="f32", **options
    )
    return dict(
        scores=row["scores_sha256"],
        selected=row["selected"],
        target=digest(path),
        draft=digest(Path(str(path) + ".df2")),
        position=start + len(ids),
    )


def normalize(row):
    """Decode Zig's fixed-size ASCII digests from either JSON string or byte array."""
    return {
        k: bytes(v).decode("ascii") if isinstance(v, list) else v
        for k, v in row.items()
    }


def run_worker(cmd, env, directory, inputs, indices, reverse, proofs, record):
    """Persist numerical controls and every reported group, even on native failure."""
    modes = (
        [False, True, True, False, False, True]
        if not reverse
        else [True, False, False, True, True, False]
    )
    request = directory / "lanes.json"
    request.write_text(
        json.dumps(
            dict(
                lanes=[inputs[i] for i in indices],
                checkpoint=str(directory / "root.kv"),
                scratch=str(directory),
                parallel=modes,
            )
        )
    )
    try:
        result = subprocess.run(
            cmd,
            env={**env, "EVON_M2_PRIVATE_LANES": str(request)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=300,
        )
        output = result.stdout
        record["exit_code"] = result.returncode
        record["stderr_sha256"] = hashlib.sha256(result.stderr).hexdigest()
        lines = result.stderr.decode(errors="replace").splitlines()
        record["failure_phase"] = [
            s for s in lines if s.startswith("Isolated lane ")
        ]
        record["bridge_errors"] = [
            s[:220] for s in lines if s.startswith("Metal: ")
        ]
        record["native_errors"] = re.findall(
            r"(?:error: |Isolated lane \d+: )([A-Za-z0-9_]+)",
            result.stderr.decode(errors="replace"),
        )
    except subprocess.TimeoutExpired as exc:
        record["timeout"] = True
        output = exc.stdout or b""
    record["events"] = [
        json.loads(line) for line in output.splitlines() if line
    ]
    if record.get("exit_code") != 0:
        raise ValueError(
            f"Independent queues did not finish: {record.get('native_errors', [])}"
        )
    ownership = [e for e in record["events"] if e["event"] == "lane"]
    if [e["slot"] for e in ownership] != list(range(len(indices))) or any(
        e["weight_views"] <= 0 or e["buffer_count"] < 102 for e in ownership
    ):
        raise ValueError(
            "Incomplete private-buffer and shared-weight verification"
        )
    results = [e for e in record["events"] if e["event"] == "observation"]
    if len(results) != len(indices) * len(modes):
        raise ValueError("Missing independent-lane results")
    record["groups"] = []
    for seq, parallel in enumerate(modes, 1):
        group = [e for e in results if e["round"] == seq]
        if [e["lane"] for e in group] != list(range(len(indices))) or any(
            e["parallel"] != parallel for e in group
        ):
            raise ValueError("Unexpected lane witnesses")
        rows = [e["result"] for e in group]
        for i, row in zip(indices, rows, strict=True):
            row["matches_reference"] = all(
                normalize(row[k]) == proofs[i][k]
                for k in ("initial", "following")
            )
            if "outputs" in proofs[i]:
                turns = row["job"]["turns"]
                row["graded_job_matches"] = all(
                    t
                    and t["eos"]
                    and t["batches"] > 0
                    and normalize(t)["tokens"] == signature
                    for t, signature in zip(
                        turns, proofs[i]["outputs"], strict=True
                    )
                )
                row["matches_reference"] &= row["graded_job_matches"]
            if (
                row["hits"] <= 0
                or row["misses"]
                or row["dispatches"] <= 0
                or row["end"] <= row["start"]
            ):
                raise ValueError("Invalid interval or uncompiled archive")
        record["groups"].append(
            dict(
                warmup=seq <= 2,
                parallel=parallel,
                elapsed_s=max(r["end"] for r in rows)
                - min(r["start"] for r in rows),
                native_sum_s=sum(r["end"] - r["start"] for r in rows),
                bits_match=all(r["matches_reference"] for r in rows),
            )
        )


def assess_pooled_jobs(record, proofs):
    """Grade the paired native transactions and report deltas in complete wall time."""
    import math

    totals = {
        mode: dict(correct=0, elapsed_s=0.0, durations=[])
        for mode in (False, True)
    }
    valid = True
    for event in record["events"]:
        if event["event"] != "observation":
            continue
        result = event["result"]
        pooled, seq = event["parallel"], event["round"]
        ref = proofs[record["tickets"][event["lane"]]]
        decisions_match = all(
            result[phase][key] == ref[phase][key]
            for phase in ("initial", "following")
            for key in ("position", "selected")
        )
        result["decisions_match"] = decisions_match
        valid &= (
            result["graded_job_matches"]
            and decisions_match
            and result["pooled_gates"] == (39 if pooled else 0)
            and (pooled or result["matches_reference"])
        )
        if seq > 2:
            totals[pooled]["correct"] += int(result["graded_job_matches"])
            totals[pooled]["durations"].append(result["end"] - result["start"])
    for group in record["groups"]:
        if not group["warmup"]:
            totals[group["parallel"]]["elapsed_s"] += group["elapsed_s"]
    for arm in totals.values():
        times = sorted(arm.pop("durations"))
        arm["p95_s"] = times[math.ceil(len(times) * 0.95) - 1]
        arm["correct_per_minute"] = 60 * arm["correct"] / arm["elapsed_s"]
    control, pooled = totals[False], totals[True]
    gain = (
        pooled["correct_per_minute"] / control["correct_per_minute"] - 1
        if control["correct"]
        else None
    )
    return dict(
        all_verdicts_match=valid,
        control=control,
        pooled=pooled,
        throughput_gain=gain,
        advances=valid
        and gain is not None
        and gain >= 0.05
        and pooled["p95_s"] <= control["p95_s"],
    )


def main():
    """Restore independently authenticated live state before every native timing interval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queue-local",
        action="store_true",
        help="Verify the two-context Metal ABI before measuring the complete worker",
    )
    parser.add_argument(
        "--tool-jobs",
        action="store_true",
        help="Run both graded turns through the private target and draft",
    )
    parser.add_argument("--origin", required=True, type=Path)
    parser.add_argument("--service", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--cross-slot-experts",
        action="store_true",
        help="Grant all private queues concurrently and alternate pooled expert work",
    )
    args = parser.parse_args()
    if args.cross_slot_experts and not (args.tool_jobs and args.queue_local):
        parser.error(
            "Cross-slot experts require both queue-local execution and graded tool jobs"
        )
    origin, _ = reviewed(args.origin)
    service, _ = reviewed(args.service)
    build = Path(os.environ["EVON_LANES_BUILD"]).resolve()
    bundle = build / "bundle"
    host = hardware.identity()
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    if (
        origin["hardware"] != host
        or service["hardware"] != host
        or origin["bundle_files"] != files
    ):
        raise ValueError(
            "The reference hardware or complete archived pipelines differ"
        )
    target, draft = config.model_path("target"), config.model_path("draft")
    for path, label in ((target, "MLX Q4"), (draft, "DFlash2")):
        for entry in model_files.catalog()[label]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    report = dict(
        hardware=host,
        worker_sha256=digest(build / "native/bin/nano"),
        bundle_files=files,
        source_sha256=digest(args.service),
        origin=[],
        cases=[],
        workers=[],
    )
    save(args.output, report)
    arm = next(a for a in service["arms"] if a["seed"] == 1208)
    observed = {r["ticket"]: r for r in arm["timeline"] if r["turn"] == 1}
    source_cases = {c["index"]: c for c in arm["trial"]["cases"]}
    ids, _ = native_input()
    cmd = native_command(
        build / "native/bin/nano",
        target,
        16384,
        knobs=config.DATA / "qwen4.json",
        draft=draft,
    )
    with model_lease(target), tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        if args.queue_local:
            from experiments.metal_queue_check import bridge, exercise

            native_dir = (
                Path(__file__).resolve().parents[1] / "native/nanoattention/src"
            )
            staged_dir = build / "source/native/nanoattention/src"
            report["bridge"] = {}
            for label, directory in (
                ("original", native_dir),
                ("queue_local", staged_dir),
            ):
                row = exercise(bridge(directory, home / (label + ".dylib")))
                row["source_sha256"] = digest(directory / "metal.m")
                report["bridge"][label] = row
                save(args.output, report)
                if (
                    not row["first"]["submitted"]
                    or row["first"]["outstanding"] != 1
                    or row["first"]["word"] != 0x13579
                    or row["second"]["word"] != 0x2468A
                    or row["first"]["retired"]
                    or row["second"]["retired"]
                    or row["after_other_close"] != 1
                    or row["second"]["submitted"] != (label == "queue_local")
                    or row["second"]["outstanding"]
                    != int(label == "queue_local")
                    or (
                        label == "original"
                        and row["second"]["error"]
                        != "fm_d2_commit: another context has pending work"
                    )
                ):
                    raise ValueError(
                        "Metal pending work did not follow the expected queue ownership"
                    )
        root = home / "root.kv"
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_", "EVON_M2_")
            )
        }
        env.update(
            EVONINFER_HOME=tmp,
            EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
            EVONINFER_QWEN4_M2MAX_BUNDLE=str(bundle),
            EVONINFER_METAL_LIMIT_MIB="65536",
            NANO_FUSED_RUNTIME="1",
            NANO_DFLASH_DCUT="0",
            NANO_SESSION_SLOTS="1",
            EVON_M2_EIGHT_PATH="vector",
            EVON_M2_BOUNDED_SHORT="1",
        )
        inputs, proofs = {}, {}
        with NativeSession(
            cmd, timeout=240, popen=partial(subprocess.Popen, env=env)
        ) as worker:
            for seq, (lo, hi) in enumerate(((0, 2048), (2048, PREFIX)), 1):
                snap = oracle(worker, root, ids[lo:hi], lo, seq, reset=not lo)
                report["origin"].append(snap)
                prior = origin["origin"][seq - 1]
                if [snap[k] for k in ("scores", "target", "draft")] != [
                    prior[k]
                    for k in ("scores_sha256", "target_sha256", "draft_sha256")
                ]:
                    raise ValueError("Independent registered root differs")
            for i in range(1, 6):
                tokens, fingerprint = native_input(1208, i)
                suffix = tokens[PREFIX:]
                if (
                    tokens[:PREFIX] != ids[:PREFIX]
                    or fingerprint != source_cases[i]["input_sha256"]
                    or observed[i]["new_rows"] != len(suffix)
                ):
                    raise ValueError(
                        "Warm reference does not reproduce a measured real API suffix"
                    )
                snap = oracle(
                    worker,
                    home / "serial.kv",
                    suffix,
                    PREFIX,
                    i * 3,
                    kv_in=str(root),
                )
                following = oracle(
                    worker,
                    home / "serial.kv",
                    [snap["selected"]],
                    snap["position"],
                    i * 3 + 1,
                )
                proofs[i] = dict(initial=snap, following=following)
                inputs[i] = dict(tokens=suffix, follow=snap["selected"])
                report["cases"].append(
                    dict(
                        index=i,
                        input_sha256=fingerprint,
                        suffix_sha256=token_hash(suffix),
                        request_id=observed[i]["request_id"],
                        width=len(suffix),
                        **proofs[i],
                    )
                )
                save(args.output, report)
        if args.tool_jobs:
            from experiments.metal_lane_jobs import prepare

            prepare(
                cmd,
                env,
                home,
                build,
                target,
                draft,
                inputs,
                proofs,
                report,
                args.output,
                oracle,
            )
        if args.cross_slot_experts:
            env["EVON_M2_CROSS_SLOT_EXPERTS"] = "1"
            report["control"] = "Independent concurrent queues"
            report["candidate"] = (
                "Concurrent queues with pooled switched gate and up"
            )
        for indices, reverse in (
            ((1, 2, 3), False),
            ((1, 2, 3, 4), True),
            ((1, 2, 3, 5), False),
            ((1, 2, 5), True),
        ):
            row = dict(
                tickets=indices, reverse=reverse, outside_before=sample()
            )
            report["workers"].append(row)
            save(args.output, report)
            try:
                run_worker(
                    cmd, env, home, inputs, indices, reverse, proofs, row
                )
                if args.cross_slot_experts:
                    row["assessment"] = assess_pooled_jobs(row, proofs)
            finally:
                row["outside_after"] = sample()
                save(args.output, report)
            print(
                "Finished",
                len(indices),
                "private queues; all states match:",
                all(g["bits_match"] for g in row["groups"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
