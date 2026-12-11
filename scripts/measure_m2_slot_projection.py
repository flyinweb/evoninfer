"""Check a compact, four-conversation batch on the real shared QKV matrix."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from desktop_download import digest
from experiments.host_load import sample
from measure_m2_agent import CONTROL
from measure_m2_expanded_shared import ROOT, extract_weights
from perf_journal import save

from evoninfer import config, hardware
from evoninfer.instance import model_lease


def source(folder):
    """Use the same production short and long tile functions as the model."""
    directory = ROOT / "native/nanoattention/src/mega"
    qwen = (directory / "qwen4.metal").read_text()
    (unroll,) = (
        s
        for s in (directory / "mlx.metal").read_text().splitlines()
        if s.startswith("#define MK_UNROLL ")
    )
    chunks = [
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;",
        unroll,
    ]
    for name in (
        "m1_unpack_u32_f4",
        "mk_q4_g64_prefill_32x16_bk64_fp32_core",
        "mk_q4_g64_prefill_64x32_bk64_f16f32_core",
    ):
        start = qwen.index("inline void " + name + "(")
        chunks.append(qwen[start : qwen.index("\n}\n", start) + 2])
    template = (
        (ROOT / "scripts/experiments/m2max_expanded_shared.metal")
        .read_text()
        .split("// Tiles have")[0]
    )
    chunks.append(template.replace("measured_q4", "long_projection"))
    short = (
        template.replace("measured_q4", "short_projection")
        .replace("64x32_bk64_f16f32", "32x16_bk64_fp32")
        .replace("2u * 32u * 36u", "2u * 16u * 68u")
        .replace("shape.z / 32u", "shape.z / 16u")
        .replace(
            "(gid / tiles) * 64u, (gid % tiles) * 32u",
            "(gid / tiles) * 32u, (gid % tiles) * 16u",
        )
    )
    chunks.append(short)
    shader = folder / "slot.metal"
    shader.write_text("\n".join(chunks))
    return digest(shader)


def main():
    """Keep all per-slot equality checks, including non-matching candidate shapes."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if hardware.identity() != json.loads(CONTROL.read_bytes())["hardware"]:
        raise ValueError("Requires the reference M2 Max")
    binary = Path(os.environ["EVON_SLOT_PROBE"]).resolve()
    target = config.model_path("target")
    report = dict(
        hardware=hardware.identity(), probe_sha256=digest(binary), workers=[]
    )
    save(args.output, report)
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        report["shader_sha256"] = source(folder)
        report["tensors"] = extract_weights(target, folder)
        for order in ("forward", "reverse"):
            worker = dict(order=order, outside_before=sample(), events=[])
            report["workers"].append(worker)
            save(args.output, report)
            with subprocess.Popen(
                [binary, folder, order], stdout=subprocess.PIPE, text=True
            ) as proc:
                for line in proc.stdout:
                    worker["events"].append(json.loads(line))
                    save(args.output, report)
                status = proc.wait()
            worker.update(exit_code=status, outside_after=sample())
            save(args.output, report)
            if status or len(worker["events"]) != 48:
                raise ValueError("Incomplete worker timings or slot outputs")
            print("Finished all four-slot measurements", order, flush=True)


if __name__ == "__main__":
    main()
