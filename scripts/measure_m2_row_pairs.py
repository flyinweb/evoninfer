"""Compare a Q4 prefill candidate with the original kernel on the reference Mac."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from measure_m2_shard_layout import probe, verify_models, worker_environment
from perf_journal import save
from profile_m2_tool_decode import token_hash

from evoninfer import config, hardware
from evoninfer.instance import model_lease
from evoninfer.vendor.qwen4_adapter import native_command

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/m2max-paired-row-order"


def summarize(worker, expert_affine=False):
    """Count only the two declared long requests in the throughput denominator."""
    requests = worker["requests"]
    paired = worker["order"] == "paired"
    if [(r["phase"], r["rows"]) for r in requests] != [
        ("cold", 2048),
        ("cold_remainder", 1189),
        ("suffix", 31),
        ("following", 1),
    ]:
        raise ValueError("Incomplete external state and timing sequence")
    cold = requests[:2]
    for row in cold:
        if not all(0 < row[k] < math.inf for k in ("prefill_seconds", "gpu_s")):
            raise ValueError("Missing native or GPU timing for a long request")
    seconds = sum(r["prefill_seconds"] for r in cold)
    return dict(
        native_s=seconds,
        tokens_per_s=sum(r["rows"] for r in cold) / seconds,
        gpu_s=sum(r["gpu_s"] for r in cold),
        disk_read_bytes=sum(r["disk_read_bytes"] for r in cold),
        launch_through_first_reply_s=cold[0]["wall_s"],
        groups=[r["sampled_q4_groups"] for r in cold],
        reference_matches=sum(r["matches_reference"] for r in requests),
        normal_pressure=all(r["pressure"] == 1 for r in requests),
        dispatch_verified=all(
            r["wide_cold_calls"] == 0
            and (r["sampled_q4_groups"] > 0) == (i < 2)
            and (
                r["affine_pair_calls"] == (39 if paired and i < 2 else 0)
                if expert_affine
                else (r["row_pair_calls"] > 0) == (paired and i < 2)
            )
            for i, r in enumerate(requests)
        ),
    )


def compare(workers):
    """Apply the registered rule independently in both opposite pair orders."""
    comparisons = []
    for control, candidate in (
        (workers[0], workers[1]),
        (workers[3], workers[2]),
    ):
        a, b = control["summary"], candidate["summary"]
        gain = b["tokens_per_s"] / a["tokens_per_s"] - 1
        comparison = dict(
            process_order=[control["position"], candidate["position"]],
            throughput_gain=gain,
            gpu_change=b["gpu_s"] / a["gpu_s"] - 1,
            equal_group_counts=a["groups"] == b["groups"],
        )
        comparison["passes"] = (
            comparison["equal_group_counts"]
            and gain >= 0.05
            and b["gpu_s"] <= a["gpu_s"]
            and all(
                s["reference_matches"] == 4
                and s["normal_pressure"]
                and s["dispatch_verified"]
                for s in (a, b)
            )
        )
        comparisons.append(comparison)
    return comparisons


def main():
    """Run ordinary, paired, paired and ordinary dispatch on one frozen agent input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expert-affine-pairs",
        action="store_true",
        help="Compare a pair of original BF16 scale and bias groups per load",
    )
    args = parser.parse_args()
    study = STUDY
    pipeline = "mk_evon_m2_q4_multi_row_pairs"
    switch = "EVON_M2_ROW_PAIRS"
    if args.expert_affine_pairs:
        study = STUDY.with_name("m2max-expert-affine-pairs")
        pipeline = "mk_evon_m2_expert_affine_pairs"
        switch = "EVON_M2_EXPERT_AFFINE_PAIRS"
    reference = (
        ROOT
        / json.loads((study / "plan.json").read_bytes())["inputs"]["reference"]
    )
    source, _ = reviewed(reference)
    case = source["cases"][0]
    ids, fingerprint = native_input(1208, case["index"])
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    binary, bundle = build / "native/bin/nano", build / "bundle"
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    identity = hardware.identity()
    if not (
        identity == source["hardware"]
        and len(ids) == 3268
        and fingerprint == case["input_sha256"]
        and token_hash(ids[3237:]) == case["suffix_sha256"]
        and files["coefficients.metal"]
        == source["bundle_files"]["coefficients.metal"]
        and pipeline in (bundle / "kernels.txt").read_text().splitlines()
    ):
        raise ValueError(
            "The reference model, hardware, input or compiled kernel differs"
        )
    target, draft = config.model_path("target"), config.model_path("draft")
    report = dict(
        hardware=identity,
        candidate_pipeline=pipeline,
        case_input_sha256=fingerprint,
        tokens_sha256=token_hash(ids),
        reference_sha256=digest(reference),
        worker_sha256=digest(binary),
        bundle_files=files,
        workers=[],
    )

    def persist():
        save(args.output, report)

    persist()
    cmd = native_command(
        binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        verify_models(target, draft)
        env = worker_environment(temp, bundle)
        for position, order in enumerate(
            ("ordinary", "paired", "paired", "ordinary"), 1
        ):
            folder = Path(temp) / str(position)
            folder.mkdir()
            worker = dict(
                position=position,
                order=order,
                outside_before=sample(),
                requests=[],
            )
            report["workers"].append(worker)
            persist()
            try:
                probe(
                    cmd,
                    {**env, switch: str(int(order == "paired"))},
                    folder,
                    ids,
                    source,
                    "0",
                    worker,
                    persist,
                    cold_start=True,
                )
                worker["summary"] = summarize(worker, args.expert_affine_pairs)
                print(
                    f"Worker {position} {order}: {worker['summary']}",
                    flush=True,
                )
            finally:
                worker["outside_after"] = sample()
                persist()
    report["comparisons"] = compare(report["workers"])
    report["advance_to_service"] = all(
        r["passes"] for r in report["comparisons"]
    )
    persist()


if __name__ == "__main__":
    main()
