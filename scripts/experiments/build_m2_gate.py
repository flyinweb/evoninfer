"""Build an experimental Qwen4 Metal kernel in an isolated serving tree."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from m2max_affine_pairs import CANDIDATE, specialize_affine_pairs
from m2max_tile_source import specialize

ROOT = Path(__file__).resolve().parents[2]
ENTRY = "kernel void mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32("


def overlay(source, register_gate):
    """Specialize only the named entry point in a hardware-validated bundle."""
    if source.count(ENTRY) != 1:
        raise ValueError("The reference Metal entry point changed")
    start = source.index(ENTRY)
    body = source.index("{", start) + 1
    end = source.index("\n}\n", body)
    return (
        source[:start]
        + "#ifdef EVONINFER_QWEN4_M2MAX\n"
        + register_gate
        + "\n#endif\n"
        + source[start:body]
        + "\n#ifdef EVONINFER_QWEN4_M2MAX\n"
        + "    evon_m2_register_gate(g_buf, u_buf, x_sorted, group_buf, arena, mx, tgid, simd, lane);\n"
        + "#else\n"
        + source[body:end]
        + "\n#endif"
        + source[end:]
    )


def main():
    """Build and check all pipelines before returning the experimental archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-build", required=True, type=Path)
    parser.add_argument(
        "--http-queues",
        action="store_true",
        help="Serve private text sessions from inherited Unix socket pairs",
    )
    parser.add_argument(
        "--verify-readiness",
        action="store_true",
        help="Observe actual speculative forward widths on the HTTP lanes",
    )
    parser.add_argument(
        "--ready-prefix",
        action="store_true",
        help="Group already-waiting private prompt suffixes on one Metal submission",
    )
    parser.add_argument(
        "--wide-terminal",
        action="store_true",
        help="Extend the verified full tool-call tape to at most 48 target rows",
    )
    parser.add_argument(
        "--terminal-pair",
        action="store_true",
        help="Verify a matching tool-call terminator with a two-row target forward",
    )
    parser.add_argument(
        "--queue-local",
        action="store_true",
        help="Give each private Metal queue its own outstanding commits and fences",
    )
    parser.add_argument(
        "--resident-counters",
        action="store_true",
        help="Record matched token counts and live checkpoint time in resident-vector",
    )
    parser.add_argument(
        "--prefill-clock",
        action="store_true",
        help="Read GPU and process counters around prefill in the wide-cold worker",
    )
    parser.add_argument(
        "--cross-slot-experts",
        action="store_true",
        help="Integrate shared expert projections in the queue-local tool-job probe",
    )
    parser.add_argument(
        "--route-capture",
        action="store_true",
        help="Capture real routed rows with a private target-forward probe",
    )
    parser.add_argument(
        "--early-submit",
        action="store_true",
        help="Compare command submission boundaries on the unchanged Metal archive",
    )
    parser.add_argument(
        "--weight-advice",
        action="store_true",
        help="Enable the experimental Qwen shared-weight read-ahead switch",
    )
    parser.add_argument(
        "--expert-affine-pairs",
        action="store_true",
        help="Compare paired BF16 metadata loads in the sorted expert gate and up projections",
    )
    parser.add_argument(
        "--short-experts",
        action="store_true",
        help="Build the bounded interleaved gate/up readers for short routed batches",
    )
    parser.add_argument(
        "--row-pairs",
        action="store_true",
        help="Compare ordinary and paired 64-row dispatch using one timed worker",
    )
    parser.add_argument(
        "--variant",
        choices=(
            "register",
            "anchor-formats",
            "semantic-root",
            "decode-profile",
            "decode-vector",
            "direct-sparse",
            "split-gate16",
            "split-projections",
            "bounded-short",
            "private-lanes",
            "shard-layout",
            "draft-dtypes",
            "wide-cold",
            "file-layout",
            "selective-layout",
            "indexed",
            "packed",
            "half",
            "joint",
            "ordered",
            "ordered-serial",
            "serial-replay",
            "resident",
            "resident-vector",
        ),
        default="register",
    )
    args = parser.parse_args()
    if (args.early_submit or args.route_capture) and (
        not args.prefill_clock
        or (args.early_submit and args.route_capture)
        or args.weight_advice
        or args.row_pairs
        or args.expert_affine_pairs
        or args.short_experts
    ):
        parser.error(
            "The submission and route probes each require the ordinary prefill clock"
        )
    if args.ready_prefix and not args.http_queues:
        parser.error("--ready-prefix requires private HTTP queues")
    if args.verify_readiness and not args.http_queues:
        parser.error("--verify-readiness requires --http-queues")
    if args.wide_terminal and not args.terminal_pair:
        parser.error("--wide-terminal requires --terminal-pair")
    if args.terminal_pair and not args.verify_readiness:
        parser.error("--terminal-pair requires --verify-readiness")
    if args.http_queues and (not args.queue_local or args.cross_slot_experts):
        parser.error(
            "--http-queues requires private, queue-local execution without expert pooling"
        )
    if args.cross_slot_experts and not args.queue_local:
        parser.error("--cross-slot-experts requires --queue-local")
    if args.queue_local and args.variant != "private-lanes":
        parser.error("--queue-local requires --variant private-lanes")
    if args.prefill_clock and args.variant != "wide-cold":
        parser.error("--prefill-clock requires --variant wide-cold")
    if args.weight_advice and not args.prefill_clock:
        parser.error("--weight-advice requires --prefill-clock")
    if args.expert_affine_pairs and (
        not args.prefill_clock
        or args.weight_advice
        or args.row_pairs
        or args.short_experts
    ):
        parser.error(
            "--expert-affine-pairs requires an otherwise unmodified prefill clock"
        )
    if args.row_pairs and (not args.prefill_clock or args.weight_advice):
        parser.error(
            "--row-pairs requires --prefill-clock without --weight-advice"
        )
    if args.short_experts and (
        not args.prefill_clock or args.row_pairs or args.weight_advice
    ):
        parser.error("--short-experts requires the ordinary prefill clock")
    if args.resident_counters and args.variant != "resident-vector":
        parser.error("--resident-counters requires --variant resident-vector")
    stage = args.output.resolve()
    stage.mkdir(parents=True, exist_ok=False)
    reference = args.reference_build.resolve()
    source = stage / "source"
    source.mkdir()
    archive = stage / "source.tar"
    subprocess.run(
        [
            "git",
            "archive",
            "-o",
            archive,
            "HEAD",
            "native/nanoattention",
            "scripts",
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(["tar", "-xf", archive, "-C", source], check=True)
    archive.unlink()
    native = source / "native/nanoattention"
    metal = native / "src/mega/qwen4.metal"
    directory = source / "scripts/experiments"
    if args.variant in {
        "indexed",
        "joint",
        "ordered",
        "ordered-serial",
        "serial-replay",
        "resident",
        "resident-vector",
    }:
        patches = (
            ["m2max_indexed_gate.patch"]
            if args.variant == "indexed"
            else ["m2max_joint_suffix.patch"]
        )
        if args.variant in {"serial-replay", "resident", "resident-vector"}:
            patches.append("m2max_serial_replay.patch")
        if args.variant in {"resident", "resident-vector"}:
            patches.append("m2max_resident_suffix.patch")
            shutil.copyfile(
                directory / "m2max_live_checkpoint.zig",
                native / "src/mega/m2max_live_checkpoint.zig",
            )
        if args.variant == "resident-vector":
            patches.append("m2max_stable_gate.patch")
            if args.resident_counters:
                patches.append("m2max_resident_counters.patch")
        if args.variant.startswith("ordered"):
            patches.append("m2max_ordered_experts.patch")
        if args.variant == "ordered-serial":
            patches.append("m2max_serial_dispatch.patch")
        for patch in patches:
            subprocess.run(
                ["patch", "-p1", "-i", str(directory / patch)],
                cwd=source,
                check=True,
            )
    elif args.variant in {
        "decode-vector",
        "direct-sparse",
        "split-gate16",
        "split-projections",
        "bounded-short",
        "private-lanes",
        "shard-layout",
        "draft-dtypes",
        "wide-cold",
        "file-layout",
        "selective-layout",
    }:
        patches = [
            "m2max_decode_profile.patch",
            "m2max_eight_rows.patch",
            "m2max_hyper_vector.patch",
        ]
        if args.variant in {
            "direct-sparse",
            "split-gate16",
            "split-projections",
            "bounded-short",
            "private-lanes",
            "shard-layout",
            "draft-dtypes",
            "wide-cold",
            "file-layout",
            "selective-layout",
        }:
            patches.append("m2max_qsa_direct.patch")
            with metal.open("a") as f:
                f.write(
                    "\n" + (directory / "m2max_qsa_direct.metal").read_text()
                )
        if args.variant in {"split-gate16", "split-projections"}:
            patches.append("m2max_split_gate16.patch")
            if args.variant == "split-projections":
                patches.append("m2max_split_projections.patch")
        elif args.variant in {
            "bounded-short",
            "private-lanes",
            "shard-layout",
            "draft-dtypes",
            "wide-cold",
            "file-layout",
            "selective-layout",
        }:
            patches.append("m2max_bounded_short.patch")
            if args.variant == "draft-dtypes":
                patches.append("m2max_draft_dtypes.patch")
            if args.variant == "wide-cold":
                patches.append("m2max_wide_cold.patch")
                if args.prefill_clock:
                    patches.append("m2max_prefix_clock.patch")
                if args.route_capture:
                    patches.append("m2max_route_capture.patch")
                    shutil.copyfile(
                        directory / "m2max_route_capture.zig",
                        native / "src/mega/evon_route_capture.zig",
                    )
                if args.early_submit:
                    patches.append("m2max_early_submit.patch")
                if args.expert_affine_pairs:
                    patches.append("m2max_expert_affine_pairs.patch")
                    metal.write_text(specialize_affine_pairs(metal.read_text()))
                if args.short_experts:
                    patches.append("m2max_short_experts.patch")
                    shutil.copyfile(
                        directory / "m2max_short_experts.zig",
                        native / "src/mega/evon_short_experts.zig",
                    )
                if args.row_pairs:
                    patches.append("m2max_row_pair_order.patch")
                if args.weight_advice:
                    patches.append("m2max_weight_advice.patch")
                    shutil.copyfile(
                        directory / "m2max_weight_advice.zig",
                        native / "src/evon_weight_advice.zig",
                    )
                with metal.open("a") as stream:
                    stream.write(
                        "\n" + (directory / "m2max_wide_cold.metal").read_text()
                    )

            if args.variant in {
                "shard-layout",
                "file-layout",
                "selective-layout",
            }:
                patches.append("m2max_shard_layout.patch")
                if args.variant == "selective-layout":
                    patches.append("m2max_selective_shards.patch")
                    shutil.copyfile(
                        directory / "m2max_selective_shards.zig",
                        native / "src/evon_selective_shards.zig",
                    )
                if args.variant == "file-layout":
                    patches.append("m2max_file_layout.patch")
            if args.variant == "private-lanes":
                patches.append("m2max_private_lanes.patch")
                if args.queue_local:
                    patches.append("m2max_queue_local.patch")
                if args.http_queues:
                    patches.append("m2max_http_queues.patch")
                    if args.verify_readiness:
                        patches.append("m2max_verify_readiness.patch")
                    if args.terminal_pair:
                        patches.append("m2max_terminal_pair.patch")
                    if args.wide_terminal:
                        patches.append("m2max_wide_tool_hint.patch")
                    if args.ready_prefix:
                        patches.append("m2max_ready_prefix.patch")
                        shutil.copyfile(
                            directory / "m2max_ready_prefix.zig",
                            native / "src/mega/evon_ready_prefix.zig",
                        )
                        with (native / "src/metal.m").open("a") as bridge:
                            bridge.write(
                                (
                                    directory / "m2max_ready_prefix.inc"
                                ).read_text()
                            )
                    shutil.copyfile(
                        directory / "m2max_http_queues.zig",
                        native / "src/mega/evon_http_queues.zig",
                    )
                if args.cross_slot_experts:
                    patches.append("m2max_cross_slot_jobs.patch")
                    shutil.copyfile(
                        directory / "m2max_expert_group.zig",
                        native / "src/mega/evon_expert_group.zig",
                    )
                    with (native / "src/metal.m").open("a") as stream:
                        stream.write(
                            (directory / "m2max_expert_events.inc").read_text()
                        )
                shutil.copyfile(
                    directory / "m2max_private_lanes.zig",
                    native / "src/mega/evon_lane_probe.zig",
                )
        for patch in patches:
            subprocess.run(
                ["patch", "-p1", "-i", str(directory / patch)],
                cwd=source,
                check=True,
            )
    elif args.variant in {"anchor-formats", "semantic-root", "decode-profile"}:
        subprocess.run(
            [
                "patch",
                "-p1",
                "-i",
                str(
                    directory
                    / ("m2max_" + args.variant.replace("-", "_") + ".patch")
                ),
            ],
            cwd=source,
            check=True,
        )
    elif args.variant == "register":
        body = directory / "m2max_register_gate.metal"
        metal.write_text(overlay(metal.read_text(), body.read_text()))
    else:
        metal.write_text(specialize(metal.read_text(), args.variant, directory))
    # The model owner and the API must use exactly the reference fusion library.
    (stage / "fusion").symlink_to(
        reference / "fusion", target_is_directory=True
    )
    subprocess.run(
        [
            "zig",
            "build",
            "nano",
            "-Doptimize=ReleaseFast",
            "-Dinferd-core="
            + str(reference / "fusion/release/libnano_inferd_core.a"),
            "--prefix",
            str(stage / "native"),
            "--summary",
            "all",
        ],
        cwd=native,
        check=True,
    )
    if args.prefill_clock and not (
        args.row_pairs or args.expert_affine_pairs or args.short_experts
    ):
        # Only the measurement boundaries changed. Keep the exact reviewed archive.
        (stage / "bundle").symlink_to(
            (reference / "bundle").resolve(strict=True),
            target_is_directory=True,
        )
        return
    if args.variant in {
        "anchor-formats",
        "semantic-root",
        "decode-profile",
        "decode-vector",
        "split-gate16",
        "split-projections",
        "bounded-short",
        "private-lanes",
        "shard-layout",
        "file-layout",
        "selective-layout",
    }:
        # Only the native session protocol changed. Reuse the measured Metal archive.
        bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve(strict=True)
        (stage / "bundle").symlink_to(bundle, target_is_directory=True)
        return
    capture = None
    if args.variant == "resident-vector":
        capture = directory / "m2max_eight_pipelines.txt"
    elif args.variant in {"direct-sparse", "draft-dtypes", "wide-cold"}:
        capture = stage / "direct-pipelines.txt"
        extra = ""
        if args.variant == "draft-dtypes":
            extra = (directory / "m2max_draft_pipelines.txt").read_text()
        elif args.variant == "wide-cold":
            extra = "mk_evon_m2_q4_shared_128x32\n"
            if args.expert_affine_pairs:
                extra += CANDIDATE + "\n"
            if args.short_experts:
                extra += "".join(
                    f"mk_evon_m2_short_{width}b{count}\n"
                    for width in ("", "w")
                    for count in (1, 2, 3)
                )
            if args.row_pairs:
                extra += "mk_evon_m2_q4_multi_row_pairs\n"
        capture.write_text(
            (directory / "m2max_eight_pipelines.txt").read_text().rstrip("\n")
            + "\nmk_qsa_attn_sparse_direct\n"
            + extra
        )
    subprocess.run(
        [
            sys.executable,
            source / "scripts/compile_qwen4_m2max.py",
            "--weights",
            "embedded",
            *(["--capture", capture] if capture is not None else []),
            "--output",
            stage / "bundle",
        ],
        env=dict(os.environ, EVONINFER_BUILD=str(stage)),
        check=True,
    )
    manifest = json.loads((stage / "bundle/manifest.json").read_bytes())
    print("Verified experimental archive", manifest["source_sha256"])


if __name__ == "__main__":
    main()
