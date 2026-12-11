"""Check independent two-turn GDN states downstream of a shared Q4 projection."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

from desktop_download import digest
from experiments.host_load import sample
from experiments.m2max_direct_tile import direct_shader
from measure_m2_agent import CONTROL
from measure_m2_expanded_shared import extract_weights
from measure_m2_slot_projection import source
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease


def additional_weights(target, folder):
    """Read the real layer-zero gates and recurrent parameters from locked shards."""
    index = json.loads((target / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    catalog = {
        rec["path"]: rec for rec in model_files.catalog()["MLX Q4"]["files"]
    }
    fields = {
        "A_log": ("BF16", [32]),
        "dt_bias": ("BF16", [32]),
        "conv1d.weight": ("BF16", [8192, 4, 1]),
    }
    for projection in ("in_proj_a", "in_proj_b"):
        for field, dtype, columns in (
            ("weight", "U32", 256),
            ("scales", "BF16", 32),
            ("biases", "BF16", 32),
        ):
            fields[projection + "." + field] = (dtype, [32, columns])
    result = {}
    verified = set()
    for field, (dtype, shape) in fields.items():
        key = "model.layers.0.linear_attn." + field
        shard = index[key]
        if shard not in verified:
            model_files.verify_file(
                target / shard, catalog[shard], lambda: None
            )
            verified.add(shard)
        with (target / shard).open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))[key]
            if header["shape"] != shape or header["dtype"] != dtype:
                raise ValueError(f"Unexpected tensor layout for {key}")
            start, end = header["data_offsets"]
            stream.seek(8 + length + start)
            raw = stream.read(end - start)
        if len(raw) != end - start:
            raise ValueError(f"Incomplete tensor {key}")
        (folder / field).write_bytes(raw)
        result[key] = dict(
            shard=shard, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
        )
    return result


def main():
    """Verify the hardware, load locked tensors and retain each native verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Compare direct private-buffer bindings at two, three and four slots",
    )
    args = parser.parse_args()
    native = Path(os.environ["EVON_SLOT_STATE_PROBE"]).resolve()
    bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    control = json.loads(CONTROL.read_bytes())
    archive = bundle / "pipelines.metallib"
    reference = control["bundle_files"]
    if (
        hardware.identity() != control["hardware"]
        or digest(archive) != reference[archive.name]
    ):
        raise ValueError(
            "Requires the reference GPU and exact source-build Metal archive"
        )
    report = dict(
        hardware=control["hardware"],
        archive_sha256=digest(archive),
        worker_sha256=digest(native),
        workers=[],
    )
    save(args.output, report)
    target = config.model_path("target")
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        source(folder)
        shader = folder / "slot.metal"
        if args.direct:
            direct_shader(
                shader,
                Path(__file__).parent / "experiments/m2max_slot_direct.metal",
            )
        report["q4_shader_sha256"] = digest(shader)
        report["tensors"] = {
            **extract_weights(target, folder),
            **additional_weights(target, folder),
        }
        sizes = (2, 3, 4) if args.direct else (4,)
        schedule = [(n, "forward") for n in sizes] + [
            (n, "reverse") for n in reversed(sizes)
        ]
        for slots, order in schedule:
            worker = dict(
                slots=slots, order=order, outside_before=sample(), events=[]
            )
            report["workers"].append(worker)
            save(args.output, report)
            with subprocess.Popen(
                [
                    native,
                    folder,
                    archive,
                    order,
                    *([str(slots)] if args.direct else []),
                ],
                stdout=subprocess.PIPE,
                text=True,
            ) as proc:
                for line in proc.stdout:
                    worker["events"].append(json.loads(line))
                    save(args.output, report)
                status = proc.wait()
            worker.update(exit_code=status, outside_after=sample())
            save(args.output, report)
            timings = [r for r in worker["events"] if r["event"] == "turn"]
            expected = 30 if args.direct else 20
            if (
                status
                or len(timings) != expected
                or len(worker["events"]) != expected + 1
            ):
                raise ValueError("Incomplete two-turn private-state checks")
            print("Completed recurrent slots", slots, order, flush=True)


if __name__ == "__main__":
    main()
