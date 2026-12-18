"""Regrade cold Metal crossover arms, including unsuccessful candidates."""

import argparse
import math
from pathlib import Path

from check_agent_32k import require, validate_arm, validate_case
from perf_journal import load, read_receipt, sha

PROFILES = ((16, 512), (32, 256), (16, 2048))


def metrics(arm, host, hashes):
    """Require verified Metal execution, cold input and complete three-turn tasks."""
    active = arm["startup"]["active"]
    base = arm["variant"] == "base"
    require(
        arm["control"] is base
        and arm["module_sha256"]
        == hashes["libggml-metal.so" if base else "module"]
        and active["kernel"] == "llama.cpp b13104 · Metal"
        and active["ple_cache_mib"] == 64
        and active["prompt_microbatch"] == arm["width"]
        and active["recurrent_checkpoints"] == 2
        and active["recirculation"] is False
        and active["compact_prefill"] is (arm["tier"] == 16),
        "Unverified Metal configuration",
    )
    rows = []
    for case in validate_arm(arm, host):
        measured = validate_case(case)
        first = case["calls"][0]
        prefill = first["prefill_s"]
        require(
            first["cached"] == 0
            and all(
                type(r["cached"]) is int and 0 <= r["cached"] <= r["prompt"]
                for r in case["calls"]
            )
            and "histogram" not in case
            and math.isfinite(prefill)
            and 0 < prefill <= measured["first_s"],
            "Invalid cold prefill",
        )
        rows.append(
            dict(
                measured,
                prefill_s=prefill,
                prompt=first["prompt"],
                hits=[r["cached"] for r in case["calls"][1:]],
            )
        )
    return rows


def compare(data, hashes, variant, order):
    """An arm cannot qualify on a favorable average with a slower task."""
    host = data["host"]
    reverse = (variant, order) == ("base", "reverse")
    require(
        data["schema"] == "evoninfer.thin.v1"
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and (
            reverse
            or (
                variant in ("scatter", "tail")
                and (
                    order in ("ab", "ba")
                    or (variant, order) == ("tail", "wide")
                )
                and hashes["libggml-metal.so"] != hashes["module"]
            )
        ),
        "Unexpected host or module",
    )
    variants = ("base", variant) if order == "ab" else (variant, "base")
    expected = [(tier, w, v) for tier, w in PROFILES for v in variants]
    if reverse:
        expected = [(32, 2048, "base"), (32, 256, "base")]
    if order == "wide":
        expected.append((32, 2048, "base"))
    require(
        [(a["tier"], a["width"], a["variant"]) for a in data["arms"]]
        == expected,
        "Missing or reordered measurements",
    )
    results = []
    arms = data["arms"]
    pairs = []
    for j in range(0, len(arms) - 1, 2):
        a, b = arms[j : j + 2]
        pairs.append((a, b) if order == "ab" else (b, a))
    if order == "wide":
        # Compare batch size with the same unmodified library on both sides.
        reference = next(
            a
            for a in arms
            if a["tier"] == 32 and a["width"] == 256 and a["control"]
        )
        pairs.append((reference, arms[-1]))
    for baseline, trial in pairs:
        base, test = [metrics(arm, host, hashes) for arm in (baseline, trial)]
        require(
            [r["prompt"] for r in base] == [r["prompt"] for r in test],
            "Input size drift",
        )
        pre, post = [sum(r["prefill_s"] for r in rows) for rows in (base, test)]
        old, new = [sum(r["wall_s"] for r in rows) for rows in (base, test)]
        passed = (
            post <= 0.97 * pre
            and new < old
            and all(
                y["prefill_s"] < x["prefill_s"]
                for x, y in zip(base, test, strict=True)
            )
        )
        results.append(
            dict(
                tier=trial["tier"],
                width=trial["width"],
                control_width=baseline["width"],
                variant=trial["variant"],
                baseline=base,
                trial=test,
                prefill_reduction=1 - post / pre,
                wall_reduction=1 - new / old,
                screen_pass=passed,
            )
        )
    return results


def grade(folder):
    """Bind a paired ledger to the predeclared source and loaded Metal modules."""
    plan_file = folder.parent.parent / "plan.json"
    plan = load(plan_file)
    status, digest = read_receipt(folder, plan, sha(plan_file))
    receipt = load(folder / "receipt.json")
    data = load(folder / "cases.json")
    require(
        status == "complete"
        and digest == sha(folder / "cases.json")
        and data["host"] == receipt["hardware"]
        and not receipt["untracked_source_sha256"]
        and "patch_sha256" not in receipt,
        "Incomplete journal",
    )
    return compare(data, receipt["inputs_sha256"], *plan["command"][-2:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    for row in grade(parser.parse_args().attempt):
        print(
            f"{row['tier']} GiB / {row['width']} · prefill reduction {row['prefill_reduction']:.2%} · wall reduction {row['wall_reduction']:.2%} · screen {row['screen_pass']}"
        )
