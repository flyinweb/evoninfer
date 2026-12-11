"""Measure the full Qwen target and DFlash2 with smaller native prefill batches."""

import argparse
import json
import os
import tempfile
from array import array
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from measure_m2_shard_layout import probe
from perf_journal import save
from profile_m2_tool_decode import numerical_difference, token_hash

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.qwen4_adapter import native_command

ORDERS = ((2048, 1536, 1024, 512, 2048), (2048, 512, 1024, 1536, 2048))


def summarize(workers):
    """Use both bracketing controls in each order. Exclude incomplete comparisons."""
    result = {}
    for group, order in enumerate(ORDERS):
        arms = [w for w in workers if w["group"] == group]
        if len(arms) != len(order) or any(
            "cold_s" not in a for a in (arms[0], arms[-1])
        ):
            continue
        reference = (arms[0]["cold_s"] + arms[-1]["cold_s"]) / 2
        for arm in arms[1:-1]:
            if "cold_s" in arm:
                result.setdefault(str(arm["batch"]), []).append(
                    dict(
                        group=group,
                        bracket_mean_s=reference,
                        cold_s=arm["cold_s"],
                        gain=reference / arm["cold_s"] - 1,
                        exact=all(
                            r["matches_reference"] for r in arm["requests"]
                        ),
                    )
                )
    return result


def main():
    """Reproduce the four real cold and resumed states for each preset and order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--worker-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, _ = reviewed(args.source)
    witness, _ = reviewed(args.worker_source)
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    worker = build / "native/bin/nano"
    bundle = build / "bundle"
    manifest = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    target, draft = config.model_path("target"), config.model_path("draft")
    preset = json.loads((config.DATA / "qwen4.json").read_bytes())
    host = hardware.identity()
    ids, case = native_input(1208, source["cases"][0]["index"])
    if (
        preset["batch"] != 2048
        or host != source["hardware"]
        or host != witness["hardware"]
        or digest(worker) != witness["worker_sha256"]
        or manifest != witness["bundle_files"]
        or manifest != source["bundle_files"]
        or case != source["cases"][0]["input_sha256"]
        or token_hash(ids) != witness["tokens_sha256"]
        or len(ids) != 3268
    ):
        raise ValueError(
            "The reference worker, hardware, input or preset changed"
        )
    report = dict(
        hardware=host,
        worker_sha256=digest(worker),
        bundle_files=manifest,
        case_sha256=case,
        tokens_sha256=token_hash(ids),
        workers=[],
    )
    baseline = {}

    def write():
        save(args.output, report)

    write()
    with model_lease(target), tempfile.TemporaryDirectory() as directory:
        for label, role in (("MLX Q4", target), ("DFlash2", draft)):
            for entry in model_files.catalog()[label]["files"]:
                model_files.verify_file(
                    role / entry["path"], entry, lambda: None
                )
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_", "EVON_M2_")
            )
        }
        env.update(
            EVONINFER_HOME=directory,
            EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
            EVONINFER_QWEN4_M2MAX_BUNDLE=str(bundle),
            EVONINFER_METAL_LIMIT_MIB="65536",
            NANO_FUSED_RUNTIME="1",
            NANO_DFLASH_DCUT="0",
            NANO_SESSION_SLOTS="1",
            EVON_M2_EIGHT_PATH="vector",
            EVON_M2_BOUNDED_SHORT="1",
        )
        for group, order in enumerate(ORDERS):
            for index, batch in enumerate(order):
                arm = dict(
                    group=group,
                    batch=batch,
                    outside_before=sample(),
                    requests=[],
                )
                report["workers"].append(arm)
                write()
                with tempfile.TemporaryDirectory(dir=directory) as temp:
                    path = Path(temp)
                    knobs = path / "knobs.json"
                    save(knobs, dict(preset, batch=batch))
                    arm["preset_sha256"] = digest(knobs)
                    cmd = native_command(
                        worker, target, 16384, knobs=knobs, draft=draft
                    )

                    def compare_scores(
                        row,
                        words,
                        *,
                        reference_worker=(group == 0 and index == 0),
                    ):
                        values = array("f", words)
                        key = row["phase"]
                        if reference_worker:
                            baseline[key] = values
                        row["score_difference"] = numerical_difference(
                            baseline[key], values
                        )

                    try:
                        probe(
                            cmd,
                            env,
                            path,
                            ids,
                            source,
                            "0",
                            arm,
                            write,
                            cold_start=True,
                            on_scores=compare_scores,
                        )
                        for row in arm["requests"]:
                            if (
                                row["prefill_forwards"]
                                != (row["rows"] + batch - 1) // batch
                            ):
                                raise ValueError(
                                    "Native batch did not match the measured preset"
                                )
                        if batch == 2048 and not all(
                            r["matches_reference"] for r in arm["requests"]
                        ):
                            raise ValueError(
                                "The baseline could not reproduce the reference states"
                            )
                        arm["cold_s"] = sum(
                            r["prefill_seconds"] for r in arm["requests"][:2]
                        )
                    except Exception as error:
                        arm.setdefault(
                            "error",
                            f"{type(error).__name__}: {str(error)[:180]}",
                        )
                        if group == 0 and index == 0:
                            raise
                    finally:
                        arm["outside_after"] = sample()
                        write()
                print(
                    "Measured prefill batch",
                    group,
                    batch,
                    arm.get("cold_s"),
                    flush=True,
                )
        report["comparisons"] = summarize(report["workers"])
        write()
        if any("error" in w for w in report["workers"]):
            raise ValueError(
                "At least one batch or control failed its native contract"
            )


if __name__ == "__main__":
    main()
