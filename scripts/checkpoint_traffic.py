"""Count active routed MLP bytes from safetensors headers without loading weights."""

import argparse
import collections
import json
import struct
from pathlib import Path


def routed_bytes(model):
    """Sum gate, up and down Q4 codes and metadata for one top-k target row."""
    config = json.loads((model / "config.json").read_text())
    text = config["text_config"]
    quant = config["quantization"]
    experts, top_k = text["num_experts"], text["num_experts_per_tok"]
    if (
        quant["bits"] != 4
        or quant["mode"] != "affine"
        or not 0 < top_k <= experts
    ):
        raise ValueError("Expected an affine Q4 routed-expert checkpoint")
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    headers = {}
    totals = collections.Counter()
    for layer in range(text["num_hidden_layers"]):
        for projection in ("gate", "up", "down"):
            for field in ("weight", "scales", "biases"):
                key = f"model.layers.{layer}.mlp.switch_mlp.{projection}_proj.{field}"
                filename = index[key]
                if filename not in headers:
                    with (model / filename).open("rb") as source:
                        length = struct.unpack("<Q", source.read(8))[0]
                        if not 0 < length < 32 * 1024**2:
                            raise ValueError(
                                "Invalid safetensors header length"
                            )
                        headers[filename] = json.loads(source.read(length))
                entry = headers[filename][key]
                begin, end = entry["data_offsets"]
                if (
                    entry["shape"][0] != experts
                    or end <= begin
                    or (end - begin) % experts
                ):
                    raise ValueError(f"Invalid expert axis in {key}")
                totals[field] += (end - begin) // experts * top_k
    return {
        "scope": "Routed MLP tensors for one target token across all decoder layers. Logical bytes. Excludes attention, shared experts, router, output head, draft, KV and runtime traffic.",
        "layers": text["num_hidden_layers"],
        "expert_count": experts,
        "experts_per_token": top_k,
        "quantization": {
            key: quant[key] for key in ("mode", "bits", "group_size")
        },
        "active_quantized_values": totals["weight"] * 2,
        "active_bytes_by_field": dict(totals),
        "active_bytes": sum(totals.values()),
    }


def main():
    """Print a machine-readable tensor-footprint report for one checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(json.dumps(routed_bytes(args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
