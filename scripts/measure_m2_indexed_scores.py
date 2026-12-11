"""Compare the indexed Q4 prefill's numerical outputs against a frozen native oracle."""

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
from measure_m2_prefill import measure_request, native_input
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def main():
    """Run both independent candidate workers and retain every scored shape."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    control = json.loads(args.control.read_bytes())
    oracle = control["arms"][0]
    inputs, case = native_input()
    if (
        hardware.identity() != control["hardware"]
        or case != control["ticket_sha256"]
        or hashlib.sha256(array("I", inputs).tobytes()).hexdigest()
        != control["native_input_sha256"]
        or oracle["name"] != "control"
    ):
        raise ValueError("Reference hardware, control arm or prompt changed")
    rows = [oracle["warmup"], *oracle["cases"]]
    if [r["length"] for r in rows] != [128, 31, 511, 512, 2048, 3268]:
        raise ValueError("The full reference prompt ladder is required")
    build = Path(os.environ["EVON_INDEXED_BUILD"]).resolve()
    preset = config.DATA / "qwen4.json"
    if digest(preset) != oracle["preset_sha256"]:
        raise ValueError("The Q4 preset changed")
    target, draft = config.model_path("target"), config.model_path("draft")
    for role, path in (("MLX Q4", target), ("DFlash2", draft)):
        for entry in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    cmd = native_command(
        build / "native/bin/nano", target, 16384, knobs=preset, draft=draft
    )
    report = dict(
        hardware=control["hardware"],
        oracle_sha256=digest(args.control),
        arms=[],
    )
    save(args.output, report)
    with model_lease(target):
        for _ in range(2):
            arm = []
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
                    cmd, timeout=180, popen=partial(subprocess.Popen, env=env)
                ) as worker:
                    for seq, reference in enumerate(rows, 1):
                        length = reference["length"]
                        outside_before = sample()
                        row = measure_request(worker, inputs[:length], seq)
                        # This study does not admit wall-clock rates to its evidence.
                        row.pop("prefill_s")
                        row.update(
                            outside_before=outside_before,
                            outside_after=sample(),
                            same_scores=row["logits_sha256"]
                            == reference["logits_sha256"],
                            same_token=row["output_id"]
                            == reference["output_id"],
                            control_dispatches=reference["dispatches"],
                        )
                        arm.append(row)
                        save(args.output, report)
                print("Captured", len(arm), "indexed prompt shapes", flush=True)


if __name__ == "__main__":
    main()
