# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "numpy>=2,<3"]
# ///
"""Measure affine precision on three expert slices of the original Qwen4 checkpoint."""

import argparse
import hashlib
import http.client
import importlib.metadata
import json
import platform
import re
import statistics
import struct
import subprocess
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SHARD = "model-00011-of-00033.safetensors"
URL = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/{SHARD}"
TENSOR = "model.language_model.layers.0.mlp.experts.gate_up_proj"
EXPERTS = (0, 127, 255)


def _remote_range(start, size):
    end = start + size - 1
    for attempt in range(3):
        request = urllib.request.Request(
            f"{URL}?range={start}-{end}&attempt={attempt}",
            headers={"Range": f"bytes={start}-{end}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as f:
                if f.status != 206 or not re.fullmatch(
                    rf"bytes {start}-{end}/\d+",
                    f.headers.get("Content-Range", ""),
                ):
                    raise ValueError(
                        "The server did not honor the bounded range request"
                    )
                data = f.read(size + 1)
                if len(data) != size:
                    raise OSError("Incomplete checkpoint range")
                return data
        except (OSError, http.client.HTTPException):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def read_part(local, start, size):
    """Read one bounded byte interval from a local shard or its pinned upstream."""
    if local is None:
        chunk = 512 * 1024
        return b"".join(
            _remote_range(start + offset, min(chunk, size - offset))
            for offset in range(0, size, chunk)
        )
    with (local / SHARD).open("rb") as f:
        f.seek(start)
        data = f.read(size)
    if len(data) != size:
        raise ValueError("Truncated checkpoint range")
    return data


def _measure(w, x, reference, bits):
    one = x[:1]
    packed, scales, biases = mx.quantize(w, group_size=64, bits=bits)
    mx.eval(packed, scales, biases)

    def project(rows):
        return mx.quantized_matmul(
            rows, packed, scales=scales, biases=biases, group_size=64, bits=bits
        )

    actual = np.asarray(project(x), dtype=np.float32)
    for _ in range(3):
        mx.eval(project(one))
    samples = []
    for _ in range(31):
        begin = time.perf_counter_ns()
        mx.eval(project(one))
        samples.append((time.perf_counter_ns() - begin) / 1000)
    return dict(
        bits=bits,
        group_size=64,
        packed_bytes=packed.nbytes + scales.nbytes + biases.nbytes,
        relative_output_l2=float(
            np.linalg.norm(actual - reference) / np.linalg.norm(reference)
        ),
        warm_one_row_median_us=statistics.median(samples),
    )


def probe(local=None):
    """Compare reconstruction at fixed inputs, and time one hot GPU projection."""
    header_size = struct.unpack("<Q", read_part(local, 0, 8))[0]
    if not 0 < header_size <= 1024**2:
        raise ValueError("Unexpected safetensors header size")
    tensor = json.loads(read_part(local, 8, header_size))[TENSOR]
    if tensor["dtype"] != "BF16" or tensor["shape"] != [256, 1024, 2048]:
        raise ValueError("Unexpected Qwen4 expert layout")
    start = 8 + header_size + tensor["data_offsets"][0]
    sampled = b"".join(
        read_part(local, start + i * 1024 * 2048 * 2, 512 * 2048 * 2)
        for i in EXPERTS
    )
    fingerprint = hashlib.sha256(sampled).hexdigest()
    if (
        fingerprint
        != "2cfc3ec791302e38ccb7c22f8a9d1339168904b472ce8e6db10a53101047cad4"
    ):
        raise ValueError("Expert slices differ from the pinned BF16 reference")
    weights = (
        (np.frombuffer(sampled, dtype="<u2").astype(np.uint32) << 16)
        .view(np.float32)
        .reshape(-1, 2048)
    )
    inputs = np.random.default_rng(20261209).standard_normal(
        (32, 2048), dtype=np.float32
    )
    reference = inputs @ weights.T
    mx.set_memory_limit(384 << 20)
    mx.set_cache_limit(32 << 20)
    w, x = mx.array(weights, dtype=mx.bfloat16), mx.array(inputs)
    results = [_measure(w, x, reference, bits) for bits in (2, 3, 4, 6, 8)]
    return dict(
        model="Qwen4-35B-A3B",
        source_revision=REVISION,
        shard=SHARD,
        tensor=TENSOR,
        expert_indices=EXPERTS,
        rows_per_expert=512,
        columns=2048,
        input_vectors=32,
        bf16_sample_bytes=len(sampled),
        sample_sha256=fingerprint,
        chip=subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        macos=platform.mac_ver()[0],
        mlx=importlib.metadata.version("mlx"),
        gpu_device=str(mx.default_device()),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Use the original BF16 shard from this directory",
    )
    print(json.dumps(probe(parser.parse_args().source_dir), indent=2))
