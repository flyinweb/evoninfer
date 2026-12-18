"""Identify interactions in the isolated Metal projection study."""

import argparse
import math
from pathlib import Path
from statistics import median

from check_agent_32k import require
from perf_journal import load, read_receipt, sha

QUANTS = ("iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs")


def analyze(data, mode="probe"):
    """Compare medians within each projection, preserving every matched pair."""
    require(
        mode in ("probe", "stores", "unroll")
        and data["schema"] == f"evoninfer.thin.{mode}.v1"
        and data["masks"] == ["base", *range(8)]
        and [(s["type"], s["k"], s["channels"]) for s in data["shapes"]]
        == [(q, k, 1048576 // k) for q in QUANTS for k in (512, 2048)],
        "Unexpected projection set",
    )
    medians = []
    for shape in data["shapes"]:
        samples = shape["gpu_us"]
        require(
            shape["bitwise"] is True
            and len(samples) == 9
            and all(
                len(row) == 18 and all(math.isfinite(v) and v > 0 for v in row)
                for row in samples
            ),
            "Missing or invalid GPU samples",
        )
        medians.append([median(row) for row in samples])
    switches = {}
    for bit, name in enumerate(
        ("static", "store", "products")
        if mode != "probe"
        else ("static", "lookahead", "tail")
    ):
        ratios = [
            row[(mask | (1 << bit)) + 1] / row[mask + 1]
            for row in medians
            for mask in range(8)
            if not mask & (1 << bit)
        ]
        slow = sum(r > 1 for r in ratios)
        switches[name] = dict(
            delta=median(ratios) - 1,
            slower=slow,
            costly=slow >= 36 and median(ratios) >= 1.10,
        )
    arms = []
    for mask in range(8):
        ratios = [row[mask + 1] / row[0] for row in medians]
        wins = sum(r < 1 for r in ratios)
        arms.append(
            dict(
                mask=mask,
                delta=median(ratios) - 1,
                wins=wins,
                advance=wins >= 9 and median(ratios) <= 0.97,
            )
        )
    return switches, arms


def grade(folder):
    """Validate raw samples against their journal receipt."""
    plan = folder.parent.parent / "plan.json"
    status, digest = read_receipt(folder, load(plan), sha(plan))
    host = load(folder / "receipt.json")["hardware"]
    require(
        status == "complete"
        and digest == sha(folder / "cases.json")
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30),
        "Unexpected probe receipt",
    )
    return analyze(
        load(folder / "cases.json"),
        load(plan)["command"][-2].removeprefix("--"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    switches, arms = grade(parser.parse_args().attempt)
    for name, row in switches.items():
        print(
            f"{name}: {row['delta']:+.2%} · slower {row['slower']}/48 · costly {row['costly']}"
        )
    for row in arms:
        print(
            f"mask {row['mask']}: {row['delta']:+.2%} · wins {row['wins']}/12 · advance {row['advance']}"
        )
