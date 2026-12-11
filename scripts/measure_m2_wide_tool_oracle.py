"""Check 33 to 48 target rows, complete rollback and continuation on the M2 Max."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import wait_idle
from experiments.terminal_pair_oracle import registered_input, state, worker_for
from measure_m2_shard_layout import verify_models
from perf_journal import save

from evoninfer import config, hardware, memory

STUDY = gate.ROOT / "docs/performance/experiments/m2max-wide-tool-verifier"


def response(frame):
    """Capture evidence of actual target width and the token choices it verified."""
    rounds = frame["verify_rounds"]
    if (
        not isinstance(rounds, list)
        or len(rounds) != frame["speculative_batches"]
        or frame["verify_trace_dropped"]
    ):
        raise ValueError("Incomplete native verifier width record")
    return state(frame) | {
        "verify_rounds": rounds,
        "hint_rounds": frame["hint_rounds"],
        "hint_accepted": frame["hint_accepted"],
        "pressure": memory.pressure(),
        "metal_bytes": frame["metal_allocated_bytes"],
        "decode_seconds": frame["decode_seconds"],
    }


def same(turns, reference):
    """Check both generated turns, their stop conditions and committed state lengths."""
    fields = ("tokens", "cache_after", "eos")
    return (
        len(turns) == len(reference) == 2
        and all(
            all(turn[key] == ref[key] for key in fields)
            and turn["archive_misses"] == 0
            and turn["pressure"] == 1
            for turn, ref in zip(turns, reference, strict=True)
        )
        and turns[1]["cache_before"] == reference[1]["cache_before"]
    )


def probes(teacher):
    """Change a single early or late token without changing length or EOS."""
    tests = {"match": teacher}
    for label, index in (("early-miss", 0), ("late-miss", -2)):
        ids = teacher.copy()
        ids[index] = 1 if ids[index] != 1 else 2
        tests[label] = ids
    return tests


def inspect_worker(build, request_ids, index, report, checkpoint):
    """Run both widths from a reset state, then continue each matched or corrected reply."""
    arm = {"worker": index, "cases": [], "passed": False}
    report["workers"].append(arm)
    checkpoint()
    query = dict(
        tokens=request_ids, reset=True, max_tokens=96, return_logits=False
    )
    following = dict(
        tokens=request_ids[-3:],
        reset=False,
        max_tokens=4,
        verify_cap=1,
        return_logits=False,
    )
    with worker_for(build, trace=True) as worker:
        teacher = worker.request(dict(query, id=1, verify_cap=1))
        arm["reference"] = [response(teacher)]
        checkpoint()
        arm["reference"].append(response(worker.request(dict(following, id=2))))
        reference = report["workers"][0]["reference"]
        arm["reference_matches"] = same(arm["reference"], reference)
        checkpoint()
        if not teacher["eos"] or not 33 <= len(reference[0]["tokens"]) <= 48:
            raise ValueError(
                "Expected a complete reference with 33 to 48 native IDs"
            )
        seq = 3
        for name, ids in probes(reference[0]["tokens"]).items():
            for wide in (False, True) if index == 1 else (True, False):
                width = len(ids) if wide else 32
                row = {
                    "probe": name,
                    "hint_ids": ids,
                    "hint_width": width,
                    "turns": [],
                }
                arm["cases"].append(row)
                checkpoint()
                generated = response(
                    worker.request(
                        dict(
                            query,
                            id=seq,
                            hint_width=width,
                            hint_ids=ids,
                            short_terminal_hint=wide,
                        )
                    )
                )
                row["turns"].append(generated)
                checkpoint()
                row["turns"].append(
                    response(worker.request(dict(following, id=seq + 1)))
                )
                seq += 2
                wide_rounds = [
                    r for r in generated["verify_rounds"] if r["rows"] > 32
                ]
                shape_ok = (
                    (not wide_rounds)
                    if not wide
                    else name == "early-miss"
                    or (
                        wide_rounds
                        and wide_rounds[0]["rows"] == len(ids)
                        and not wide_rounds[0]["pipeline"]
                    )
                )
                if wide and name == "match":
                    shape_ok = (
                        shape_ok
                        and len(generated["verify_rounds"]) == 1
                        and generated["hint_accepted"] == len(ids) - 1
                    )
                if wide and name == "late-miss":
                    shape_ok = (
                        shape_ok
                        and len(generated["verify_rounds"]) > 1
                        and generated["tokens"][-2] != ids[-2]
                    )
                row["shape_ok"] = bool(shape_ok)
                row["matches_reference"] = same(row["turns"], reference)
                row["passed"] = row["shape_ok"] and row["matches_reference"]
                checkpoint()
    arm["passed"] = (
        arm["reference_matches"]
        and all(r["passed"] for r in arm["cases"])
        and len(arm["cases"]) == 6
    )
    checkpoint()


def main():
    """Check both independent workers against the frozen services and oracle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    p = json.loads((STUDY / "plan.json").read_bytes())
    prior, receipt = reviewed(gate.ROOT / p["inputs"]["parent_pair"])
    bundle = {
        f.name: digest(f) for f in (build / "bundle").iterdir() if f.is_file()
    }
    host = hardware.identity()
    fusion = digest(build / "fusion/release/libnano_inferd_core.dylib")
    if (
        host != prior["hardware"]
        or fusion != receipt["inputs_sha256"]["fusion"]
        or bundle != prior["bundle_files"]
    ):
        raise ValueError("Reference hardware or model runtime assets differ")
    verify_models(config.model_path("target"), config.model_path("draft"))
    ids, ticket = registered_input(build)
    report = dict(
        hardware=host,
        input_sha256=ticket,
        bundle_files=bundle,
        worker_sha256=digest(build / "native/bin/nano"),
        fusion_sha256=fusion,
        workers=[],
        passed=False,
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    for i in (1, 2):
        wait_idle()
        try:
            inspect_worker(build, ids, i, report, checkpoint)
        except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
            report["workers"][-1]["error"] = f"{type(exc).__name__}: {exc}"[
                :350
            ]
            checkpoint()
            if memory.pressure() == 4:
                raise
    report["passed"] = len(report["workers"]) == 2 and all(
        w["passed"] for w in report["workers"]
    )
    checkpoint()
    print(
        "Wide target verifier state qualification:",
        report["passed"],
        flush=True,
    )


if __name__ == "__main__":
    main()
