"""Size published representations of Qwen4-35B-A3B from pinned file manifests."""

import json

from evoninfer import config, hardware, memory

GIB = 1 << 30


def plan(ram_gib=None, total_mib=0):
    """Compare weight files to a clean-install or explicit engine budget."""
    if ram_gib is not None and ram_gib <= 0:
        raise ValueError("--ram-gib must be positive")
    if total_mib < 0:
        raise ValueError("--total-mib must be zero or positive")
    physical = (
        hardware.identity()["ram_bytes"] if ram_gib is None else ram_gib * GIB
    )
    if not physical:
        raise ValueError("Supply --ram-gib when host memory is unavailable")
    catalog = json.loads((config.DATA / "qwen4-precisions.json").read_text())
    budget = memory.effective_limit(total_mib, physical)
    for item in catalog["variants"]:
        item["resident_headroom_bytes"] = (
            min(budget, physical) - item["weight_bytes"]
        )
    release = next(v for v in catalog["variants"] if v["status"] == "release")
    return {
        **catalog,
        "physical_bytes": physical,
        "budget_bytes": budget,
        "release_with_draft_bytes": release["weight_bytes"]
        + catalog["draft_weight_bytes"],
    }


def display(report):
    """Format an offline weight comparison without inferring runtime support."""
    budget = report["budget_bytes"] / GIB
    lines = [
        f"Qwen4-35B-A3B  |  {report['physical_bytes'] / GIB:g} GiB RAM  |  {budget:g} GiB engine budget",
        f"{'Weight format':<19} {'Files (GiB)':>12} {'Room (GiB)':>12}  {'Reader':<14} Status",
    ]
    for variant in report["variants"]:
        lines.append(
            f"{variant['name']:<19} {variant['weight_bytes'] / GIB:>12.2f} "
            f"{variant['resident_headroom_bytes'] / GIB:>+12.2f}  {variant['reader']:<14} {variant['status']}"
        )
    lines += [
        f"Release Q4 with its BF16 DFlash2 draft occupies {report['release_with_draft_bytes'] / GIB:.2f} GiB of weight files.",
        "Room assumes all target files stay in RAM. Runtime, draft, context and caches need additional space.",
        "Disk-backed IQ1_S maps 19.81 GiB from SSD. Model setup checks for a 12 GiB engine budget and 4 GiB for macOS and apps.",
        "The release row has passed evoninfer serving tests on the 96 GiB M2 Max.",
    ]
    return "\n".join(lines)
