"""Compare two lossless Q4 memory layouts on real M2 Max expert weights."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from desktop_download import digest
from perf_journal import save

from evoninfer import config, hardware, model_files


def main():
    """Verify the original shard and preserve two independent Metal runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    host = hardware.identity()
    if (host["chip"], host["gpu_cores"], host["ram_bytes"]) != (
        "Apple M2 Max",
        38,
        96 << 30,
    ):
        raise ValueError("Expected the 38-core M2 Max with 96 GiB")
    model = config.model_path("target")
    cat = {
        record["path"]: record
        for record in model_files.catalog()["MLX Q4"]["files"]
    }
    index_file = "model.safetensors.index.json"
    model_files.verify_file(model / index_file, cat[index_file], lambda: None)
    index = json.loads((model / index_file).read_bytes())["weight_map"]
    shards = {
        index["model.layers.0.mlp.switch_mlp.gate_proj." + k]
        for k in ("weight", "scales", "biases")
    }
    for shard in sorted(shards):
        model_files.verify_file(model / shard, cat[shard], lambda: None)
    probe = Path(os.environ["EVON_M2_LAYOUT_PROBE"]).resolve()
    shader = Path(__file__).parent / "experiments/m2max_group64_layout.metal"
    report = dict(
        hardware=host,
        probe_sha256=digest(probe),
        shards=sorted(shards),
        runs=[],
    )
    save(args.output, report)
    for _ in range(2):
        value = json.loads(
            subprocess.check_output(
                [probe, model, "--packed-q4", shader], text=True
            )
        )
        if (
            not value["verified_every_output_bit"]
            or value["outputs_compared_per_sample"] != 131072
            or len(value["measurements"]) != 6
            or any(
                len(m["gpu_us_per_projection"]) != 12
                for m in value["measurements"]
            )
        ):
            raise ValueError("Missing GPU output comparisons or samples")
        report["runs"].append(value)
        save(args.output, report)


if __name__ == "__main__":
    main()
