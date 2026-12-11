"""Compare the first and subsequent independent prefills within one M2 Max worker."""

import argparse
import math
import os
import subprocess
import tempfile
import time
from functools import partial
from pathlib import Path
from statistics import median

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import monitor
from measure_m2_prefill import native_input
from measure_m2_shard_layout import verify_models, worker_environment
from perf_journal import save
from profile_m2_agent_kernels import score
from profile_m2_tool_decode import token_hash

from evoninfer import config, hardware, memory
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def replay(cmd, env, tokens, reference, snap, record, persist, count=4):
    """Run identical logical resets in one process and preserve each verdict."""
    launch = time.monotonic()
    with NativeSession(
        cmd, timeout=240, popen=partial(subprocess.Popen, env=env)
    ) as worker:
        record["pid"] = worker.process.pid
        for index in range(1, count + 1):
            row = dict(
                request=index, reset=True, input_sha256=token_hash(tokens)
            )
            record["requests"].append(row)
            persist()
            start = time.monotonic()
            reply = worker.request(
                dict(
                    id=index,
                    tokens=tokens,
                    max_tokens=0,
                    reset=True,
                    static_prefix=0,
                    verify_cap=1,
                    return_logits=True,
                    kv_out=str(snap),
                    kv_dtype="f32",
                )
            )
            end = time.monotonic()
            row["request_wall_s"] = end - start
            if index == 1:
                record["launch_to_first_reply_s"] = end - launch
            row["pressure"] = memory.pressure()
            for field in (
                "cache_before",
                "cache_after",
                "reused_prefix_tokens",
                "static_prefix_reused",
                "wide_cold_calls",
                "sampled_q4_groups",
                "prefill_forwards",
                "qwen4_m2max_archive_hits",
                "qwen4_m2max_archive_misses",
                "prefill_seconds",
                "prefill_gpu_seconds",
                "prefill_usage_before",
                "prefill_usage_after",
            ):
                row[field] = reply[field]
            if "weight_advice_bytes" in reply:
                for field in (
                    "weight_advice_bytes",
                    "weight_advice_ranges",
                    "worker_peak_bytes",
                ):
                    row[field] = reply[field]
            persist()
            values = score(reply, 0, len(tokens))
            actual = dict(
                scores=values["scores_sha256"],
                selected=values["selected"],
                target=digest(snap),
                draft=digest(Path(str(snap) + ".df2")),
                position=reply["cache_after"],
            )
            row.update(
                actual=actual,
                dispatches=values["dispatches"],
                matches_reference=actual == reference["actual"],
            )
            before = row["prefill_usage_before"]
            after = row["prefill_usage_after"]
            for field in ("pageins", "disk_read_bytes"):
                row[field] = after[field] - before[field]
            persist()
            if not (
                row["matches_reference"]
                and reply["id"] == index
                and row["reused_prefix_tokens"]
                == row["static_prefix_reused"]
                == 0
                and row["wide_cold_calls"] == 0
                and row["prefill_forwards"] == 1
                and row["sampled_q4_groups"] == reference["sampled_q4_groups"]
                and row["dispatches"] == reference["dispatches"]
                and row["qwen4_m2max_archive_hits"] > 0
                and 0 < row["prefill_gpu_seconds"] < math.inf
                and 0 < row["prefill_seconds"] < math.inf
                and min(row["pageins"], row["disk_read_bytes"]) >= 0
            ):
                raise ValueError(
                    "Prefix state, execution geometry or counters changed"
                )


def comparison(requests):
    """Apply the preregistered first-versus-resident comparison within this worker."""
    first, *resident = requests
    result = {}
    for field in (
        "prefill_seconds",
        "prefill_gpu_seconds",
        "pageins",
        "disk_read_bytes",
    ):
        steady = median(row[field] for row in resident)
        result[field] = dict(
            first=first[field],
            resident_median=steady,
            difference=first[field] - steady,
        )
    native = result["prefill_seconds"]
    result["first_penalty"] = (
        native["difference"] >= 0.25
        and native["first"] >= 1.15 * native["resident_median"]
    )
    result["gpu_tracks_penalty"] = (
        result["first_penalty"]
        and result["prefill_gpu_seconds"]["difference"]
        >= 0.75 * native["difference"]
    )
    return result


def advice_pairs(workers):
    """Charge loader and first-response costs and compare matched opposite orders."""
    pairs = []
    for i in range(0, len(workers), 2):
        control, hinted = sorted(
            workers[i : i + 2], key=lambda w: w["weight_advice"]
        )
        if control["weight_advice"] or not hinted["weight_advice"]:
            raise ValueError("Each pair requires one worker per setting")
        first_control = control["launch_to_first_reply_s"]
        first_hint = hinted["launch_to_first_reply_s"]
        steady_control = control["requests"][1]["prefill_seconds"]
        steady_hint = hinted["requests"][1]["prefill_seconds"]
        peak_delta = (
            hinted["requests"][-1]["worker_peak_bytes"]
            - control["requests"][-1]["worker_peak_bytes"]
        )
        pairs.append(
            dict(
                control_worker=control["worker"],
                hinted_worker=hinted["worker"],
                first_wall_reduction=1 - first_hint / first_control,
                resident_time_ratio=steady_hint / steady_control,
                peak_delta_bytes=peak_delta,
                qualifies=10 * first_hint <= 9 * first_control
                and 10 * steady_hint <= 11 * steady_control
                and peak_delta <= (1 << 30),
            )
        )
    return pairs


def main():
    """Verify the prior ordinary-tile case and execute the declared process order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--weight-advice",
        type=Path,
        metavar="REPLAY_LEDGER",
        help="Compare bounded shared-weight read-ahead to the ordinary loader",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source, _ = reviewed(args.source)
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    bundle = build / "bundle"
    binary = build / "native/bin/nano"
    prior = source["workers"][0]
    reference = prior["requests"][0]
    ids, fingerprint = native_input(1208, 1)
    tokens = ids[:2048]
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    identity = hardware.identity()
    if not (
        source["hardware"] == identity
        and files == source["bundle_files"]
        and prior["mode"] == "64"
        and reference["phase"] == "cold"
        and reference["matches_reference"]
        and reference["wide_cold_calls"] == 0
        and fingerprint == source["input_sha256"]
        and token_hash(ids) == source["tokens_sha256"]
        and token_hash(tokens) == reference["input_sha256"]
    ):
        raise ValueError(
            "The reference request, hardware or Metal archive changed"
        )
    report = dict(
        hardware=identity,
        worker_sha256=digest(binary),
        bundle_files=files,
        reference_sha256=digest(args.source),
        case_input_sha256=fingerprint,
        prefix_tokens=len(tokens),
        input_sha256=token_hash(tokens),
        workers=[],
    )
    order = [False] * 4
    request_count = 4
    if args.weight_advice:
        replay_source, _ = reviewed(args.weight_advice)
        if (
            replay_source["reference_sha256"] != report["reference_sha256"]
            or replay_source["input_sha256"] != report["input_sha256"]
            or replay_source["bundle_files"] != files
            or replay_source["hardware"] != identity
        ):
            raise ValueError("The reviewed same-worker protocol changed")
        report["replay_sha256"] = digest(args.weight_advice)
        order = [False, True, True, False, True, False, False, True]
        request_count = 2
    persist = partial(save, args.output, report)
    persist()
    target, draft = config.model_path("target"), config.model_path("draft")
    cmd = native_command(
        binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        verify_models(target, draft)
        env = dict(
            worker_environment(temp, bundle),
            EVON_M2_WIDE_COLD="0",
            EVON_M2_SHARD_LAYOUT="0",
        )
        for index, hinted in enumerate(order, 1):
            folder = Path(temp) / str(index)
            folder.mkdir()
            record = dict(worker=index, requests=[], host={})
            if args.weight_advice:
                record["weight_advice"] = hinted
                env["EVON_M2_WEIGHT_ADVICE"] = "1" if hinted else "0"
            report["workers"].append(record)
            try:
                with monitor(record["host"], enforce=False):
                    replay(
                        cmd,
                        env,
                        tokens,
                        reference,
                        folder / "prefix.kv",
                        record,
                        persist,
                        request_count,
                    )
                if args.weight_advice:
                    expected = (851460096, 436) if hinted else (0, 0)
                    for row in record["requests"]:
                        if (
                            row["weight_advice_bytes"],
                            row["weight_advice_ranges"],
                        ) != expected or row["worker_peak_bytes"] <= 0:
                            raise ValueError(
                                "The shared-weight ranges or peak counter changed"
                            )
                else:
                    record["comparison"] = comparison(record["requests"])
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                persist()
            print(
                f"Completed worker {index}, {request_count} full-state comparisons",
                flush=True,
            )
    workers = report["workers"]
    clean = all(
        not w["host"]["contended"]
        and all(r["pressure"] == 1 for r in w["requests"])
        for w in workers
    )
    report["uncontended"] = clean
    if args.weight_advice:
        report["pairs"] = advice_pairs(workers)
        report["advance_to_service"] = clean and all(
            p["qualifies"] for p in report["pairs"]
        )
    else:
        report.update(
            repeatable_first_penalty=clean
            and all(w["comparison"]["first_penalty"] for w in workers),
            repeatable_gpu_penalty=clean
            and all(w["comparison"]["gpu_tracks_penalty"] for w in workers),
        )
    persist()


if __name__ == "__main__":
    main()
