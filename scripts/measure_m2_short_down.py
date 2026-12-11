"""Check one shared indirect MoE down-projection on real short Agent suffixes."""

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
from measure_m2_state import capture
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command

WIDTHS = (29, 30, 31, 32, 33, 34)


def scores(reply):
    """Check the production vocabulary and return its bitwise identity and argmax."""
    values = array("f", reply["prefill_logits"])
    if (
        len(values) != 248320
        or not reply["qwen4_m2max_embedded"]
        or reply["qwen4_m2max_archive_misses"]
    ):
        raise ValueError("Incomplete Q4 vocabulary or specialized pipeline")
    return hashlib.sha256(values.tobytes()).hexdigest(), max(
        range(len(values)), key=values.__getitem__
    )


def main():
    """Measure each real suffix length after restoring a shared conversation prefix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = Path(os.environ["EVON_BASE_BUILD"]).resolve()
    bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    measured = Path(os.environ["EVON_SHORT_DOWN_BUILD"]).resolve()
    control_path = (
        Path(__file__).resolve().parents[1]
        / "docs/evidence/m2max-candidate-release-source-timing.json"
    )
    control = json.loads(control_path.read_bytes())
    if (
        hardware.identity() != control["hardware"]
        or digest(base / "native/bin/nano") != control["native_sha256"]
        or {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
        != control["bundle_files"]
    ):
        raise ValueError(
            "Expected the reference M2 Max, worker and Metal archive"
        )
    ids, ticket = native_input()
    prefix = len(ids) - max(WIDTHS)
    if prefix != 3234:
        raise ValueError("Frozen agent prompt changed")
    target, draft = config.model_path("target"), config.model_path("draft")
    for role, path in (("MLX Q4", target), ("DFlash2", draft)):
        for file in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / file["path"], file, lambda: None)
    report = dict(
        hardware=hardware.identity(),
        ticket_sha256=ticket,
        native_input_sha256=hashlib.sha256(
            array("I", ids).tobytes()
        ).hexdigest(),
        prefix=prefix,
        arms=[],
    )
    save(args.output, report)
    reference = {}
    with model_lease(target):
        for index in range(3):
            baseline = index == 0
            build = base if baseline else measured
            archive = bundle if baseline else measured / "bundle"
            arm = dict(
                name=("reference", "direct-first", "joined-first")[index],
                native_sha256=digest(build / "native/bin/nano"),
                bundle_files={
                    p.name: digest(p) for p in archive.iterdir() if p.is_file()
                },
                cases=[],
            )
            report["arms"].append(arm)
            save(args.output, report)
            with tempfile.TemporaryDirectory() as home:
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(
                        ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_")
                    )
                }
                env.update(
                    EVONINFER_HOME=home,
                    EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
                    EVONINFER_QWEN4_M2MAX_BUNDLE=str(archive),
                    NANO_FUSED_RUNTIME="1",
                    NANO_DFLASH_DCUT="0",
                    NANO_SESSION_SLOTS="1",
                    NANO_PREFIX_CACHE="1",
                    NANO_PREFIX_HOT_MIB="4096",
                )
                command = native_command(
                    build / "native/bin/nano",
                    target,
                    16384,
                    knobs=config.DATA / "qwen4.json",
                    draft=draft,
                )
                with NativeSession(
                    command,
                    timeout=180,
                    popen=partial(subprocess.Popen, env=env),
                ) as worker:
                    query = dict(
                        reset=True,
                        max_tokens=0,
                        return_logits=True,
                        static_prefix=prefix,
                        prefix_boundary=prefix,
                        prefix_scope="short-agent-down",
                        verify_cap=1,
                    )
                    warm = worker.request(dict(query, id=1, tokens=ids))
                    fingerprint, chosen = scores(warm)
                    arm["warmup"] = dict(
                        scores_sha256=fingerprint,
                        selected=chosen,
                        position=warm["cache_after"],
                        reused=warm["static_prefix_reused"],
                    )
                    save(args.output, report)
                    if (
                        arm["warmup"] != report["arms"][0]["warmup"]
                        or arm["warmup"]["reused"] != 0
                    ):
                        raise ValueError("The cold starting checkpoint changed")
                    seq = 1
                    first = index == 2
                    order = (
                        (False,)
                        if baseline
                        else (first, not first, not first, first)
                    )
                    for width in WIDTHS:
                        for rep, joined in enumerate(order):
                            seq += 2
                            opts = (
                                {} if baseline else {"m2_joined_down": joined}
                            )
                            before = sample()
                            reply = worker.request(
                                dict(
                                    query,
                                    id=seq,
                                    tokens=ids[: prefix + width],
                                    **opts,
                                )
                            )
                            after = sample()
                            fingerprint, chosen = scores(reply)
                            row = dict(
                                width=width,
                                joined=joined,
                                reused=reply["static_prefix_reused"],
                                position=reply["cache_after"],
                                scores_sha256=fingerprint,
                                selected=chosen,
                                gpu_s=reply.get("prefill_gpu_seconds"),
                                wall_s=reply["prefill_seconds"],
                                dispatches=reply["dispatches"],
                                joined_calls=reply.get("joined_down_calls", 0),
                                outside_before=before,
                                outside_after=after,
                            )
                            if width in (31, 34) and rep < 2:
                                row["state"] = capture(worker, home, seq + 1)
                            if baseline:
                                reference[width] = row
                            ref = reference[width]
                            row["same_scores"] = (
                                row["scores_sha256"] == ref["scores_sha256"]
                                and row["selected"] == ref["selected"]
                            )
                            if "state" in row:
                                row["same_state"] = row["state"] == ref["state"]
                            arm["cases"].append(row)
                            save(args.output, report)
                            if (
                                row["reused"] != prefix
                                or row["position"] != prefix + width
                                or (row["joined_calls"] > 0) != joined
                                or (
                                    not baseline
                                    and not (
                                        row["gpu_s"] > 0 and row["wall_s"] > 0
                                    )
                                )
                            ):
                                raise ValueError(
                                    "The real short-suffix branch, checkpoint or timing was not observed"
                                )
                print(
                    arm["name"],
                    len(arm["cases"]),
                    sum(r["same_scores"] for r in arm["cases"]),
                    flush=True,
                )


if __name__ == "__main__":
    main()
