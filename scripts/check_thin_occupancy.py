"""Recompute panel padding from the diagnostic run without using its timings."""

import argparse
from collections import Counter
from pathlib import Path

from check_agent_32k import require, validate_case
from grade_thin_metal import PROFILES
from perf_journal import load, read_receipt, sha


def summarize(groups, batch):
    """Count rounded rows, leaving partial prompt batches out of the estimate."""
    full = Counter()
    for key, histogram in groups.items():
        tokens, width, _ = map(int, key.split("/"))
        counts = {int(size): count for size, count in histogram.items()}
        panels = sum(counts.values())
        require(
            128 <= tokens <= batch
            and width in (512, 2048)
            and len(counts) == len(histogram)
            and panels > 0
            and panels % 256 == 0
            and all(
                0 <= n <= tokens and type(c) is int and c > 0
                for n, c in counts.items()
            )
            and sum(n * c for n, c in counts.items())
            == panels // 256 * tokens * 8,
            "Incomplete or inconsistent route counts",
        )
        if tokens == batch:
            full.update(counts)
    nonempty = sum(full.values()) - full[0]
    require(nonempty > 0, "No complete maps")

    def rows(tile):
        return sum(((n + tile - 1) // tile) * tile * c for n, c in full.items())

    return dict(
        maps=sum(full.values()) // 256,
        small=sum(full[i] for i in range(1, 9)) / nonempty,
        issued16=rows(16),
        issued8=rows(8),
        useful=rows(1),
    )


def grade(folder):
    """Bind structural observations to the instrumented module and cold task."""
    plan_path = folder.parent.parent / "plan.json"
    plan = load(plan_path)
    receipt = load(folder / "receipt.json")
    status, digest = read_receipt(folder, plan, sha(plan_path))
    data = load(folder / "cases.json")
    require(
        status == "complete"
        and digest == sha(folder / "cases.json")
        and data["host"] == receipt["hardware"]
        and [(a["tier"], a["width"]) for a in data["arms"]] == list(PROFILES),
        "Incomplete occupancy study",
    )
    rows = []
    for arm in data["arms"]:
        (case,) = arm["cases"]
        guard = arm["guard"]
        active = arm["startup"]["active"]
        require(
            arm["variant"] == "trace"
            and arm["module_sha256"] == receipt["inputs_sha256"]["module"]
            and arm["startup"]["status"] == "pass"
            and active["prompt_microbatch"] == arm["width"]
            and "error" not in arm
            and guard["blocked"] is False
            and 0
            < guard["peak_bytes"]
            <= guard["limit_bytes"]
            == (arm["tier"] * 3 // 4) << 30
            and case["kind"] == "agent"
            and case["calls"][0]["cached"] == 0,
            "Invalid diagnostic arm",
        )
        validate_case(case)
        rows.append(summarize(case["histogram"], arm["width"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    for (tier, batch), row in zip(
        PROFILES, grade(parser.parse_args().attempt), strict=True
    ):
        print(
            f"{tier} GiB / {batch} · {row['maps']:,} maps · small {row['small']:.2%}"
            f" · issued rows {row['issued16']:,} to {row['issued8']:,}"
            f" · reduction {1 - row['issued8'] / row['issued16']:.2%}"
        )
