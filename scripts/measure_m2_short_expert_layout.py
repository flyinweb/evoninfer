"""Measure paired expert tiles in a full Qwen4 worker with restored agent inputs."""

import argparse
import json
import math
import os
import statistics
import tempfile
from functools import partial
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from measure_m2_shard_layout import probe, verify_models, worker_environment
from perf_journal import save
from profile_m2_agent_kernels import score
from profile_m2_tool_decode import token_hash

from evoninfer import config, hardware, memory
from evoninfer.instance import model_lease
from evoninfer.vendor.qwen4_adapter import native_command

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/m2max-short-expert-layout"
ORIGIN = 3237
PACKED_BYTES = 4 * 288 * 1024 * 1024


def replay(worker, record, ids, folder, persist):
    """Restore both native caches from the same on-disk root for every sample."""
    root = folder / "root.kv"
    snap = folder / "short.kv"
    for batch in range(11):
        for width in (8, 31) if batch % 2 == 0 else (31, 8):
            tokens = ids[ORIGIN : ORIGIN + width]
            reply = worker.request(
                dict(
                    id=100 + len(record["restores"]),
                    tokens=tokens,
                    kv_in=str(root),
                    kv_out=str(snap),
                    kv_dtype="f32",
                    max_tokens=0,
                    verify_cap=1,
                    return_logits=True,
                )
            )
            result = score(reply, ORIGIN, ORIGIN + width)
            row = dict(
                width=width,
                warmup=batch == 0,
                input_sha256=token_hash(tokens),
                state=dict(
                    scores=result["scores_sha256"],
                    selected=result["selected"],
                    target=digest(snap),
                    draft=digest(Path(str(snap) + ".df2")),
                    position=ORIGIN + width,
                ),
                native_s=result["prefill_seconds"],
                gpu_s=reply["prefill_gpu_seconds"],
                short_expert_calls=reply["short_expert_calls"],
                short_expert_bytes=reply["short_expert_bytes"],
                archive_misses=reply["qwen4_m2max_archive_misses"],
                metal_bytes=reply["metal_allocated_bytes"],
                physical_bytes=memory.footprint(worker.process.pid),
                pressure=memory.pressure(),
            )
            record["restores"].append(row)
            persist()


def validate(run, reference):
    """Check every scored word, whole-model state, timing and selection counter."""
    interleaved = run["profile"] == "interleaved"
    pool = PACKED_BYTES if interleaved else 0
    calls = 12 if interleaved else 0
    phases = run["requests"]
    initial_ok = [(r["phase"], r["short_expert_calls"]) for r in phases] == [
        ("cold", 0),
        ("cold_remainder", 0),
        ("suffix", calls),
        ("following", 0),
    ] and all(r["matches_reference"] for r in phases)
    samples = run["restores"]
    if len(samples) != 22 or len(phases) != 4:
        raise ValueError("Incomplete restored or external measurements")
    exact = all(
        r["state"] == reference[r["width"]] and r["short_expert_calls"] == calls
        for r in samples
    )
    metadata = all(
        r["short_expert_bytes"] == pool and r["pressure"] == 1
        for r in [*phases, *samples]
    )
    timed = [r for r in samples if not r["warmup"]]
    if any(
        not (0 < r[p] < math.inf) for r in timed for p in ("gpu_s", "native_s")
    ):
        raise ValueError("A native or Metal timing interval is missing")
    medians = {}
    for width in (8, 31):
        rows = [r for r in timed if r["width"] == width]
        if len(rows) != 10:
            raise ValueError("Expected ten timed restores per width")
        medians[str(width)] = {
            k: statistics.median(r[k] for r in rows)
            for k in ("gpu_s", "native_s")
        }
    return dict(
        valid=exact and initial_ok and metadata,
        external_states=initial_ok,
        short_states_and_selection=exact,
        pressure_and_capacity=metadata,
        median=medians,
        pooled={k: sum(r[k] for r in timed) for k in ("gpu_s", "native_s")},
        launch_to_first_reply_s=phases[0]["wall_s"],
    )


def compare(control, candidate):
    """Compare the declared consecutive workers in each process order."""
    a, b = control["summary"], candidate["summary"]
    ratio = {k: b["pooled"][k] / v for k, v in a["pooled"].items()}
    median_ratio = {
        w: b["median"][w]["gpu_s"] / v["gpu_s"] for w, v in a["median"].items()
    }
    return dict(
        control=control["position"],
        candidate=candidate["position"],
        pooled_time_ratio=ratio,
        median_gpu_time_ratio=median_ratio,
        passes=a["valid"]
        and b["valid"]
        and max(ratio.values()) <= 0.99
        and max(median_ratio.values()) <= 1.02,
    )


def main():
    """Run four fresh processes with the frozen inputs and one compiled archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reference = (
        ROOT
        / json.loads((STUDY / "plan.json").read_bytes())["inputs"]["reference"]
    )
    source, _ = reviewed(reference)
    case = source["cases"][0]
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    # Production prompt preparation checks the worker path before tokenizing.
    os.environ["EVONINFER_BUILD"] = str(build)
    ids, fingerprint = native_input(1208, case["index"])
    binary, bundle = build / "native/bin/nano", build / "bundle"
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    kernels = set((bundle / "kernels.txt").read_text().splitlines())
    if not (
        hardware.identity() == source["hardware"]
        and case["index"] == 1
        and len(ids) == ORIGIN + 31
        and fingerprint == case["input_sha256"]
        and token_hash(ids[ORIGIN:]) == case["suffix_sha256"]
        and files["coefficients.metal"]
        == source["bundle_files"]["coefficients.metal"]
        and all(
            f"mk_evon_m2_short_{p}b{n}" in kernels
            for p in ("", "w")
            for n in (1, 2, 3)
        )
    ):
        raise ValueError(
            "Reference input, hardware or compiled archive mismatch"
        )
    report = dict(
        hardware=source["hardware"],
        case_input_sha256=fingerprint,
        input_tokens_sha256=token_hash(ids),
        reference_sha256=digest(reference),
        worker_sha256=digest(binary),
        bundle_files=files,
        workers=[],
    )

    def persist():
        save(args.output, report)

    persist()
    target, draft = config.model_path("target"), config.model_path("draft")
    cmd = native_command(
        binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        verify_models(target, draft)
        env = worker_environment(temp, bundle)
        for position, profile in enumerate(
            ("ordinary", "interleaved", "interleaved", "ordinary"), 1
        ):
            folder = Path(temp) / str(position)
            folder.mkdir()
            record = dict(
                position=position,
                profile=profile,
                outside_before=sample(),
                requests=[],
                restores=[],
            )
            report["workers"].append(record)
            persist()
            try:
                probe(
                    cmd,
                    {
                        **env,
                        "EVON_M2_SHORT_EXPERT_LAYOUT": str(
                            int(profile == "interleaved")
                        ),
                    },
                    folder,
                    ids,
                    source,
                    "0",
                    record,
                    persist,
                    cold_start=True,
                    after_phases=partial(
                        replay,
                        record=record,
                        ids=ids,
                        folder=folder,
                        persist=persist,
                    ),
                )
                if position == 1:
                    # The independent ledger covers 31 rows. Ordinary warmup
                    # supplies the unseen eight-row oracle, repeated on worker four.
                    references = {
                        8: record["restores"][0]["state"],
                        31: case["initial"],
                    }
                record["summary"] = validate(record, references)
                print(profile, position, record["summary"], flush=True)
            finally:
                record["outside_after"] = sample()
                persist()
    workers = report["workers"]
    report["comparisons"] = [
        compare(workers[0], workers[1]),
        compare(workers[3], workers[2]),
    ]
    report["advance_to_service"] = all(
        r["passes"] for r in report["comparisons"]
    )
    persist()


if __name__ == "__main__":
    main()
