"""Measure Apple MPS and Accelerate alongside the native Q4 projection on the M2 Max."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_expanded_shared import ROOT, extract_shader, extract_weights
from perf_journal import save

from evoninfer import config, hardware
from evoninfer.instance import model_lease


def main():
    """Compare full real-weight outputs and all wall timings with opposite worker orders."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    reference, _ = reviewed(args.reference)
    binary = Path(os.environ["EVON_M2_COOPERATIVE_PROBE"]).resolve()
    target = config.model_path("target")
    report = dict(
        hardware=hardware.identity(),
        binary=digest(binary),
        source_sha256=digest(args.reference),
        workers=[],
    )
    if report["hardware"] != reference["hardware"]:
        raise ValueError("Expected the reference 96 GiB M2 Max")
    save(args.output, report)
    with model_lease(target), tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        report["tensors"] = extract_weights(target, path)
        if report["tensors"] != reference["tensors"]:
            raise ValueError("Changed original Q4 weights or affine terms")
        extract_shader(path, False)
        shader = path / "cooperative.metal"
        shader.write_text(
            (path / "probe.metal").read_text()
            + "\n"
            + (
                ROOT / "scripts/experiments/m2max_cooperative_projection.metal"
            ).read_text()
        )
        report["shader_sha256"] = digest(shader)
        for index, order in enumerate(("forward", "reverse")):
            expected = {
                e["rows"]: e["sha256"]
                for e in reference["workers"][index]["events"]
                if e["event"] == "complete"
            }
            if set(expected) != {512, 1189, 2048}:
                raise ValueError("Missing registered signed-input references")
            row = dict(order=order, outside_before=sample(), events=[])
            report["workers"].append(row)
            save(args.output, report)
            with subprocess.Popen(
                [binary, path, order], stdout=subprocess.PIPE, text=True
            ) as proc:
                try:
                    for line in proc.stdout:
                        event = json.loads(line)
                        row["events"].append(event)
                        if (
                            event.get("rows")
                            and event["reference_sha256"]
                            != expected[event["rows"]]
                        ):
                            raise ValueError("The native Q4 reference changed")
                        if event.get("event") in {"warmup", "timing"}:
                            if (
                                event["wall_ms"] <= 0
                                or event["words"] != event["rows"] * 8192
                            ):
                                raise ValueError(
                                    "Incomplete full output or timing"
                                )
                            if event["route"] == "native" and (
                                event["changed_words"]
                                or event["output_sha256"]
                                != expected[event["rows"]]
                            ):
                                raise ValueError(
                                    "The ordinary kernel changed between repetitions"
                                )
                        save(args.output, report)
                    row["exit_code"] = proc.wait(timeout=30)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    row["outside_after"] = sample()
                    save(args.output, report)
            events = row["events"]
            if row["exit_code"] or [
                sum(e["event"] == name for e in events)
                for name in ("prepared", "reference", "warmup", "timing")
            ] != [1, 3, 15, 60]:
                raise ValueError(
                    "Incomplete preparation, reference, warmup or matched routes"
                )
            for width in expected:
                for route in ("native", "mps", "blas", "split8", "split4"):
                    trials = [
                        v
                        for v in events
                        if v.get("rows") == width
                        and v.get("route") == route
                        and v["event"] in {"warmup", "timing"}
                    ]
                    if [v["round"] for v in trials] != list(range(5)):
                        raise ValueError(
                            "An Apple layout was missing a registered round"
                        )
            print(
                "Completed",
                order,
                "worker with all 75 measured and warmup projections.",
                flush=True,
            )


if __name__ == "__main__":
    main()
