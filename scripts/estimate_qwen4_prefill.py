"""Count selected Qwen4 projection MACs from a local GGUF header, without inference.

Use only the first 39 transformer blocks, before final output cropping. This
reports nominal matrix work, not device instructions, FLOPS or a speed limit.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from check_agent_32k import require, validate_case
from perf_journal import load, read_receipt, sha


def projections(reader):
    """Exclude attention scores, recurrence, PLE and small auxiliary projections."""

    def meta(label):
        return int(reader.get_field("qwen4exp." + label).contents())

    blocks = meta("block_count") - meta("nextn_predict_layers")
    routes = meta("expert_used_count")
    experts = meta("expert_count")
    require(
        (blocks, routes, experts) == (40, 8, 256),
        "Unexpected Qwen4 architecture",
    )
    shapes = {t.name: tuple(map(int, t.shape)) for t in reader.tensors}
    work = Counter()
    for layer in range(blocks - 1):
        prefix = f"blk.{layer}."

        def add(group, name, *, routed=False, prefix=prefix):
            shape = shapes[prefix + name + ".weight"]
            require(
                (len(shape) == 3 and shape[2] == experts)
                if routed
                else len(shape) == 2,
                "Projection shape",
            )
            work[group] += math.prod(shape[:2]) * (routes if routed else 1)

        for side in ("gate", "up", "down"):
            add("routed", "ffn_" + side + "_exps", routed=True)
            add("shared", "ffn_" + side + "_shexp")
        for path in ("attn", "ffn"):
            add("hyper_connection", "hc_" + path + "_down_inject")
            add("hyper_connection", "hc_" + path + "_up")
        if prefix + "attn_qkv_gate.weight" in shapes:
            add("linear_attention", "attn_qkv_gate")
            add("linear_attention", "ssm_out")
        else:
            for name in ("q", "k", "v", "output"):
                add("full_attention", "attn_" + name)
    return dict(work)


def estimate(macs, case):
    """Budget the full prompt at 30 output tok/s even with zero decode cost."""
    result = validate_case(case)
    first = case["calls"][0]
    require(
        first["cached"] == 0 and first["prefill_s"] > 0,
        "Need an uncached prompt",
    )
    work = 2 * sum(macs.values()) * first["prompt"] / 1e12
    deadline = result["tokens"] / 30
    return dict(
        prompt=first["prompt"],
        output=result["tokens"],
        nominal_teraops=work,
        cold_s=first["prefill_s"],
        nominal_tops=work / first["prefill_s"],
        all_time_for_prefill_s=deadline,
        optimistic_required_tops=work / deadline,
    )


def main():
    """Bind the operation count to an exact guarded model run."""
    import gguf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("pack", type=Path)
    args = parser.parse_args()
    plan = args.attempt.parent.parent / "plan.json"
    receipt = load(args.attempt / "receipt.json")
    status, _ = read_receipt(args.attempt, load(plan), sha(plan))
    data = load(args.attempt / "cases.json")
    require(
        status == "complete"
        and sha(args.pack)
        == receipt["inputs_sha256"]["pack"]
        == data["pack_sha256"],
        "Wrong source attempt or model",
    )
    work = projections(gguf.GGUFReader(str(args.pack)))
    result = dict(
        mac_per_token=work,
        case_sha256=receipt["case_sha256"],
        tasks={c["kind"]: estimate(work, c) for c in data["long"]},
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
