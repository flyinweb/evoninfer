"""Match a local Mac to a supported Qwen4 execution profile."""

import functools
import json
import re

from evoninfer import config, paged_model

GIB = 1 << 30


@functools.lru_cache(maxsize=1)
def catalog():
    """Load the reviewed SKUs and memory floors used by setup and the website."""
    return json.loads((config.DATA / "mac-hardware.json").read_text())


def chip_info(host):
    """Describe a chip without using its name to enable CPU instructions."""
    chip = (host.get("chip") or "").removeprefix("Apple ").strip()
    match = re.fullmatch(r"(M[0-9]+)(?: (?:Pro|Max|Ultra))?", chip)
    generation = match[1] if match else ""
    family = catalog()["families"].get(generation)
    known = next((d for d in catalog()["devices"] if d["name"] == chip), None)
    cpu = "Automatic"
    if family:
        cpu = (
            "Dot product"
            if family == 7
            else "INT8 matrix"
            if generation in ("M2", "M3")
            else "SME if available"
        )
    return dict(
        chip=chip,
        family=family,
        cpu=cpu,
        listed=bool(
            known
            and host.get("ram_bytes") in {m * GIB for m in known["memory"]}
        ),
    )


def default_context(physical, budget):
    """Size one Work conversation under the active memory limits."""
    for item in catalog()["profiles"]:
        if physical >= item["ram"] * GIB and budget >= item["budget"] * GIB:
            if item["id"] == "q4" and (
                physical < 64 * GIB or budget < 48 * GIB
            ):
                return config.CONTEXT
            return item["context"]
    return config.CONTEXT


def recommend(host, budget, *, native, paged, sparse, metal_limit=0):
    """Select by installed memory, actual caps, device capability and reader availability."""
    physical = host.get("ram_bytes") or 0
    device = chip_info(host)
    metal = paged_model.metal_available(host)
    bounded = min(budget, metal_limit or budget)
    if (
        host.get("arch") != "arm64"
        or not host.get("os", "").startswith("macOS ")
        or physical - budget < 4 * GIB
    ):
        return None
    for item in catalog()["profiles"]:
        if physical < item["ram"] * GIB or bounded < item["budget"] * GIB:
            continue
        name = item["id"]
        if name.startswith("q4"):
            if not (native and metal):
                continue
        elif not paged or physical >= 64 * GIB:
            # Do not silently trade away weight precision on high-memory Macs.
            continue
        elif name == "iq2" and not (sparse and metal):
            continue
        elif not metal and name != "iq1":
            continue
        context = min(item["context"], default_context(physical, bounded))
        engine = "Metal" if metal else "CPU"
        if name.startswith("iq") and metal and sparse:
            engine += " + Splash PLE"
        if name.startswith("q4") and item["draft"]:
            engine += " + DFlash2"
        return dict(item, context=context, engine=engine, device=device)
    return None


@functools.lru_cache(maxsize=1)
def _tool_grades():
    return json.loads((config.DATA / "mac-tool-grades.json").read_bytes())


def tool_reference(variant, draft):
    """Match the studied target and draft combination, including target-only Q4."""
    data = _tool_grades()
    for score in data["profiles"]:
        if (score["variant"], score["draft"]) == (variant, draft):
            host = data["host"]
            return dict(score, chip=host["chip"], ram=host["ram_bytes"] // GIB)
    return None


def profiles():
    """Enumerate documented memory options, never a Cartesian product of nonexistent Macs."""
    for item in catalog()["devices"]:
        for ram in item["memory"]:
            host = dict(
                chip="Apple " + item["name"],
                ram_bytes=ram * GIB,
                os="macOS ",
                arch="arm64",
                gpu_cores=1,
            )
            budget = ram * GIB * 3 // 4
            profile = recommend(
                host, budget, native=True, paged=True, sparse=True
            )
            if not profile:
                raise ValueError(f"Unassigned Mac profile {item['name']} {ram}")
            yield dict(
                chip=item["name"],
                ram=ram,
                budget=budget / GIB,
                profile=profile["id"],
                context=profile["context"],
                engine=profile["engine"],
                cpu=profile["device"]["cpu"],
                family=profile["device"]["family"],
                reference=item.get("launch", item["reference"])
                if ram == 512
                else item["reference"],
            )
