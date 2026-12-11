"""Time an exact, pre-expanded Q4 projection using real M2 Max weights."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from desktop_download import digest
from experiments import m2max_palette
from experiments.host_load import sample
from experiments.m2max_shared_pack import specialize
from measure_m2_agent import CONTROL
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease

ROOT = Path(__file__).resolve().parents[1]
N, K = 8192, 2048
PREFIX = "model.layers.0.linear_attn.in_proj_qkv."


def extract_shader(folder, compact, palette=False):
    """Include the same production accumulation, nibble loader and unroll pragma."""
    directory = ROOT / "native/nanoattention/src/mega"
    source = (directory / "qwen4.metal").read_text()
    parts = [
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;"
    ]
    (unroll,) = (
        line
        for line in (directory / "mlx.metal").read_text().splitlines()
        if line.startswith("#define MK_UNROLL ")
    )
    parts.append(unroll)
    for name in (
        "m1_unpack_u32_f4",
        "mk_q4_g64_prefill_64x32_bk64_f16f32_core",
    ):
        start = source.index(f"inline void {name}(")
        parts.append(source[start : source.index("\n}\n", start) + 2])
    wrapper = (
        ROOT / "scripts/experiments/m2max_expanded_shared.metal"
    ).read_text()
    if compact:
        parts.append(specialize(parts[-1]))
        baseline = wrapper[: wrapper.index("// Tiles have")]
        parts.append(
            baseline.replace(
                "void measured_q4(", "void measured_packed("
            ).replace(
                "mk_q4_g64_prefill_64x32_bk64_f16f32_core(",
                "evon_packed_q4_core(",
            )
        )
        parts.append(
            (ROOT / "scripts/experiments/m2max_shared_pack.metal").read_text()
        )
    elif palette:
        parts.append(m2max_palette.specialize(parts[-1]))
        baseline = wrapper[: wrapper.index("// Tiles have")]
        parts.append(
            baseline.replace(
                "void measured_q4(", "void measured_palette("
            ).replace(
                "mk_q4_g64_prefill_64x32_bk64_f16f32_core(",
                "evon_palette_core(",
            )
        )
    parts.append(wrapper)
    output = folder / "probe.metal"
    output.write_text("\n".join(parts))
    return digest(output)


def extract_weights(target, folder):
    """Verify the source shard and copy the three named tensor slices byte for byte."""
    index = json.loads((target / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    files = {
        rec["path"]: rec for rec in model_files.catalog()["MLX Q4"]["files"]
    }
    verified = set()
    result = {}
    for field, expected, dtype in (
        ("weight", [N, K // 8], "U32"),
        ("scales", [N, K // 64], "BF16"),
        ("biases", [N, K // 64], "BF16"),
    ):
        key = PREFIX + field
        shard = index[key]
        if shard not in verified:
            model_files.verify_file(target / shard, files[shard], lambda: None)
            verified.add(shard)
        with (target / shard).open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            meta = json.loads(stream.read(size))[key]
            if meta["shape"] != expected or meta["dtype"] != dtype:
                raise ValueError(f"Unexpected model tensor {key}")
            start, end = meta["data_offsets"]
            stream.seek(8 + size + start)
            raw = stream.read(end - start)
        if len(raw) != end - start:
            raise ValueError("Incomplete Q4 tensor")
        (folder / field).write_bytes(raw)
        result[key] = dict(
            shard=shard, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)
        )
    return result


def main():
    """Retain preparation, warmups, complete comparisons and every paired timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--compact",
        action="store_true",
        help="Keep the affine matrix in packed 4-bit tiles",
    )
    modes.add_argument(
        "--palette",
        action="store_true",
        help="Share exact FP32 entries across affine groups",
    )
    args = parser.parse_args()
    binary = Path(os.environ["EVON_M2_EXPANDED_PROBE"]).resolve()
    target = config.model_path("target")
    if hardware.identity() != json.loads(CONTROL.read_bytes())["hardware"]:
        raise ValueError("Requires the reference M2 Max")
    report = dict(
        hardware=hardware.identity(), probe_sha256=digest(binary), workers=[]
    )
    save(args.output, report)
    with model_lease(target), tempfile.TemporaryDirectory() as home:
        folder = Path(home)
        report["shader_sha256"] = extract_shader(
            folder, args.compact, args.palette
        )
        report["tensors"] = extract_weights(target, folder)
        if args.palette:
            from check_m2_uplift import reviewed

            oracle, _ = reviewed(
                ROOT
                / "docs/performance/experiments/m2max-shared-weight-expansion/attempts/20261210T223507Z-2d4d3691/cases.json"
            )
            if report["tensors"] != oracle["tensors"]:
                raise ValueError(
                    "The real QKV tensor slices differ from the reviewed projection"
                )
        mode = (
            ["palette"] if args.palette else ["compact"] if args.compact else []
        )
        for order in ("forward", "reverse"):
            worker = dict(order=order, outside_before=sample(), events=[])
            report["workers"].append(worker)
            save(args.output, report)
            if args.palette:
                prep = Path(os.environ["EVON_M2_PALETTE_PREP"]).resolve()
                check = subprocess.run(
                    [prep, folder], stdout=subprocess.PIPE, text=True
                )
                worker["preparation"] = [
                    json.loads(line) for line in check.stdout.splitlines()
                ]
                worker["prepare_exit_code"] = check.returncode
                save(args.output, report)
                check.check_returncode()
                worker["palette_files"] = {
                    name: digest(folder / name)
                    for name in ("palette-ids", "palette-f32")
                }
                save(args.output, report)
            with subprocess.Popen(
                [binary, folder, order, *mode],
                stdout=subprocess.PIPE,
                text=True,
            ) as proc:
                for line in proc.stdout:
                    worker["events"].append(json.loads(line))
                    save(args.output, report)
                status = proc.wait()
            worker.update(exit_code=status, outside_after=sample())
            save(args.output, report)
            if (
                status
                or len([r for r in worker["events"] if r["event"] == "timing"])
                != 24
            ):
                raise ValueError(
                    "The real projection failed to complete its checked timings"
                )
            print(
                "Completed expansion and all three output matrices",
                order,
                flush=True,
            )


if __name__ == "__main__":
    main()
