"""Compile the pinned Qwen4/DFlash2 workload for the 38-core, 96 GiB M2 Max."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from evoninfer import config
from evoninfer.hardware import identity

ROOT = Path(__file__).resolve().parents[1]
TARGET_LAYOUT = (
    "d14dc6ee3ddb963bb8d3e3d9a9ea765bd618ee6167ae0543d0a617bc0eebba2b"
)
PINS = {
    (
        "target",
        "config.json",
    ): "437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db",
    (
        "target",
        "model.safetensors.index.json",
    ): "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d",
    (
        "draft",
        "config.json",
    ): "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    (
        "draft",
        "model.safetensors",
    ): "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
}


def digest(path):
    """Hash the input without copying the checkpoint into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target_layout(directory):
    """Pin every tensor header and file size, in the native loader's order."""
    result = hashlib.sha256()
    for index in range(1, 8):
        path = directory / f"model-{index:05d}-of-00007.safetensors"
        with path.open("rb") as stream:
            size = path.stat().st_size
            prefix = stream.read(8)
            length = int.from_bytes(prefix, "little")
            if (
                len(prefix) != 8
                or not 0 < length <= 1 << 20
                or size < length + 8
            ):
                raise ValueError(f"Invalid tensor metadata in {path.name}")
            header = stream.read(length)
            if len(header) != length:
                raise ValueError(f"Incomplete tensor metadata in {path.name}")
            result.update(struct.pack("<Q", size) + prefix + header)
    return result.hexdigest()


def coefficients(shard):
    """Read the ten physical BF16 tables referenced by the five draft layers."""
    result = []
    with shard.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length < 1 << 20:
            raise ValueError("Invalid draft safetensors header")
        header = json.loads(f.read(length))
        for layer in range(5):
            for bank in ("attention_conv", "mlp_conv"):
                name = f"layers.{layer}.{bank}.base_kernel"
                tensor = header[name]
                begin, end = tensor["data_offsets"]
                offset = 8 + length + begin
                if (
                    tensor["shape"] != [2, 2, 2048]
                    or tensor["dtype"] != "BF16"
                    or end - begin != 16384
                    or begin < 0
                    or offset % 8
                ):
                    raise ValueError(f"Unexpected layout for {name}")
                f.seek(offset)
                data = f.read(end - begin)
                if len(data) != 16384:
                    raise ValueError(f"Incomplete tensor {name}")
                result.append((name, offset, data))
    starts = sorted(offset for _, offset, _ in result)
    if any(
        right < left + 16384
        for left, right in zip(starts[:-1], starts[1:], strict=True)
    ):
        raise ValueError("Overlapping draft tensor offsets")
    return result


def shader_tables(tables):
    """Keep the original BF16 bit patterns and safetensors byte offsets."""
    source, cases = [], []
    for name, offset, data in tables:
        symbol = "q4m2_" + name.replace(".", "_")
        source.append(f"constant ushort4 {symbol}[2048] = {{")
        for words in struct.iter_unpack("<4H", data):
            source.append(
                "ushort4(" + ",".join(f"0x{w:04x}" for w in words) + "),"
            )
        source.append("};")
        cases.append(
            f"case {offset}ul: return as_type<float4>(uint4({symbol}[index]) << 16u);"
        )
    source.extend(
        [
            "inline float4 qwen4_m2max_conv_weight(device const uchar *w, ulong offset, uint dtype, uint index) {",
            "switch (offset) {",
            *cases,
            "default: return mk_fast_load4(w, offset, dtype, index);",
            "}",
            "}",
        ]
    )
    return "\n".join(source) + "\n"


def verify_coefficients(tables, suffix, temp_dir):
    """Compare every GPU result, including the unknown-offset fallback, by bits."""
    oracle = temp_dir / "draft-weights.bin"
    oracle.write_bytes(
        struct.pack("<10Q", *(offset for _, offset, _ in tables))
        + b"".join(data for _, _, data in tables)
    )
    result = json.loads(
        subprocess.check_output(
            [
                "swift",
                ROOT / "scripts/check_qwen4_m2max_weights.swift",
                suffix,
                oracle,
            ]
        )
    )
    if result != {"coefficient_words": 81920, "fallback_words": 8192}:
        raise ValueError("Incomplete GPU coefficient comparison")
    return result


def pipeline_names(path, *, require_phases=True):
    """Accept only kernel names emitted by the worker's first pipeline dispatch."""
    names = sorted(set(path.read_text().splitlines()))
    if not names or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in names
    ):
        raise ValueError("Invalid or empty pipeline capture")
    if require_phases and not (
        any(n.startswith("df_") for n in names)
        and any("prefill" in n for n in names)
    ):
        raise ValueError("Capture a prefill and a DFlash2 generation first")
    return names


def main():
    """Build the archive, require a strict reload, then publish the complete directory."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--capture",
        type=Path,
        help="Extend the built-in Qwen4 workload with a local pipeline capture",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--weights", choices=("buffered", "embedded"), default="buffered"
    )
    args = p.parse_args()
    machine = identity()
    if (machine["chip"], machine["gpu_cores"], machine["ram_bytes"]) != (
        "Apple M2 Max",
        38,
        96 << 30,
    ):
        p.error(
            "This compiler targets the 38-core M2 Max with 96 GiB of memory"
        )
    if args.output.exists():
        p.error("Choose a new output directory")
    for (role, name), expected in PINS.items():
        if digest(config.model_path(role) / name) != expected:
            p.error(f"The {role} {name} differs from the pinned checkpoint")
    if target_layout(config.model_path("target")) != TARGET_LAYOUT:
        p.error("The seven target shards differ from the pinned tensor layout")
    names = pipeline_names(ROOT / "scripts/fixtures/qwen4-m2max-kernels.txt")
    if args.capture is not None:
        names = sorted(
            set(names).union(pipeline_names(args.capture, require_phases=False))
        )
    tables = coefficients(config.model_path("draft") / "model.safetensors")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "profile"
        stage.mkdir(mode=0o700)
        suffix = stage / "coefficients.metal"
        suffix.write_text(
            shader_tables(tables) if args.weights == "embedded" else ""
        )
        weight_check = (
            verify_coefficients(tables, suffix, Path(tmp))
            if args.weights == "embedded"
            else None
        )
        kernels = stage / "kernels.txt"
        kernels.write_text("\n".join(names) + "\n")
        archive = stage / "pipelines.metallib"
        tool = Path(tmp) / "archive"
        subprocess.run(
            [
                "swiftc",
                ROOT / "scripts/metal_pipeline_archive.swift",
                "-o",
                tool,
            ],
            check=True,
        )
        for action in ("qwen4-build", "qwen4-check"):
            data = json.loads(
                subprocess.check_output(
                    [
                        tool,
                        action,
                        ROOT / "native/nanoattention/src/mega",
                        archive,
                        kernels,
                        suffix,
                    ]
                )
            )
            if (
                data["compute_functions"] != len(names)
                or data["pipeline_errors"]
            ):
                raise ValueError(f"Incomplete Metal {action}")
        manifest = dict(
            format=1,
            profile="qwen4-35b-a3b-dflash2-m2max-38",
            weights=args.weights,
            target_revision=config.MODEL_FILES["target"][1],
            target_layout_sha256=TARGET_LAYOUT,
            draft_revision=config.MODEL_FILES["draft"][1],
            os_build=subprocess.check_output(
                ["/usr/bin/sw_vers", "-buildVersion"], text=True
            ).strip(),
            gpu_cores=38,
            ram_gib=96,
            hidden=2048,
            expert_width=512,
            experts=256,
            top_k=8,
            quantization_bits=4,
            quantization_group=64,
            draft_layers=5,
            draft_taps=2,
            draft_group_channels=16,
            coefficient_check=weight_check,
            source_sha256=data["source_sha256"],
            base_sha256=data["base_sha256"],
            coefficients_sha256=digest(suffix),
            archive_sha256=digest(archive),
            archive_bytes=archive.stat().st_size,
            kernels_sha256=digest(kernels),
            pipeline_count=len(names),
            embedded_bytes=sum(len(x[2]) for x in tables)
            if args.weights == "embedded"
            else 0,
            draft_tables=[
                dict(
                    name=name,
                    offset=offset,
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
                for name, offset, payload in tables
            ],
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        stage.rename(args.output)
    print(f"Verified {len(names)} pipelines in {args.output}")


if __name__ == "__main__":
    main()
