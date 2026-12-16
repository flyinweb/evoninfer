"""Turn explicit workload choices into a reviewable, fixed-revision setup plan."""

import hashlib
import json
from pathlib import Path

from evoninfer import (
    config,
    hardware,
    memory,
    model_files,
    model_transfer,
    paged_model,
    precision,
    preferences,
)
from evoninfer import setup_runtime as runtime

RELEASE = "MLX Q4"
PEAK = 65587053192
WORKLOADS = {"agent": 1, "long": 1, "parallel": 4}


def _version(text):
    try:
        return tuple(int(i) for i in (text.split(".") + ["0", "0"])[:3])
    except ValueError:
        return (0, 0, 0)


def _recommend(
    variants,
    native,
    budget,
    reference,
    arch,
    paged=False,
    physical=0,
    *,
    sparse_metal=False,
):
    weights = {v["name"]: v["weight_bytes"] for v in variants}
    if native and budget > weights[RELEASE]:
        selected = RELEASE
        reason = (
            "This installed Metal engine supports the pinned affine Q4 weights."
        )
    elif (
        sparse_metal
        and physical >= 32 * precision.GIB
        and budget >= 24 * precision.GIB
        and physical - budget >= 4 * precision.GIB
    ):
        selected = paged_model.BALANCED
        reason = (
            "Use Metal for the model and keep the n-gram table on SSD. "
            "IQ2_XXS preserves more weight precision than IQ1_S and leaves room for the agent."
        )
    elif (
        paged
        and budget >= paged_model.MIN_BUDGET
        and physical - budget >= 4 * precision.GIB
    ):
        selected = paged_model.VARIANT
        reason = (
            f"This Mac gives Qwen4 {budget / precision.GIB:g} GiB and leaves "
            f"{(physical - budget) / precision.GIB:g} GiB for macOS and apps. "
            "The model reads selected weights from SSD for one conversation."
        )
    elif paged:
        selected = paged_model.VARIANT
        reason = (
            f"This Mac has {physical / precision.GIB:g} GiB installed and a {budget / precision.GIB:g} GiB engine limit. "
            "Disk-backed Qwen4 needs 12 GiB for the engine and 4 GiB for macOS and apps. Adjust the limit, download files only or connect to another Mac."
        )
    elif arch in ("x86_64", "i386", "AMD64"):
        formats = sorted(
            (v for v in variants if v["reader"] == "libllama"),
            key=lambda v: v["weight_bytes"],
        )
        fits = [v for v in formats if v["weight_bytes"] < budget]
        selected = (fits[-1] if fits else formats[0])["name"]
        reason = "GGUF can be prepared for a separate CPU reader. This release has no Intel inference worker."
    elif budget >= weights["MLX Q3 text"]:
        selected = "MLX Q3 text"
        reason = "The text-only Q3 weights fit the target-file budget. This build can prepare them for a compatible reader."
    else:
        selected = min(variants, key=lambda v: v["weight_bytes"])["name"]
        reason = "This is the smallest published weight package in the catalog. Local serving on this configuration has not been qualified."
    return dict(
        recommended=selected,
        reason=reason,
        draft_recommended=bool(
            selected == RELEASE
            and (reference or physical >= 96 * precision.GIB)
            and budget >= PEAK
        ),
    )


def overview(store):
    """Show all published variants and the evidence for the local recommendation."""
    host = hardware.identity()
    profile = preferences.read(store)["profile"]
    physical = host.get("ram_bytes") or 0
    budget = min(
        physical, memory.effective_limit(profile["total_mib"], physical)
    )
    runtime_info = runtime.installation()
    variants = json.loads((config.DATA / "qwen4-precisions.json").read_text())[
        "variants"
    ]
    native = (
        host["arch"] == "arm64"
        and host["os"].startswith("macOS ")
        and runtime_info["available"]
        and _version(host["os"].removeprefix("macOS "))
        >= _version(runtime_info["minimum"] or "0")
    )
    reference = (
        native
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and physical == 96 * precision.GIB
        and host["os"] == "macOS 26.6.2"
    )
    paged = bool(
        host["arch"] == "arm64"
        and host["os"].startswith("macOS ")
        and _version(host["os"].removeprefix("macOS ")) >= (13, 3, 0)
        and runtime_info.get("gguf_available")
    )
    sparse = paged and bool(runtime_info.get("sparse_rows"))
    metal = paged and paged_model.metal_available(host)
    supported = (
        list(paged_model.MINIMUM)
        if sparse and metal
        else [paged_model.VARIANT]
        if paged
        else []
    )
    suggestion = _recommend(
        variants,
        native,
        budget,
        reference,
        host["arch"],
        paged,
        physical,
        sparse_metal=sparse and metal,
    )
    return dict(
        host=host,
        workloads={
            name: (profile["context"], slots)
            for name, slots in WORKLOADS.items()
        },
        variants=variants,
        **suggestion,
        native=native,
        paged=paged,
        paged_variants=supported,
        paged_metal=metal,
        sparse_rows=sparse,
        reference=reference,
        kernels=runtime.kernel_profiles(reference),
        runtime_minimum=runtime_info["minimum"],
        runtime_dependencies=runtime_info["dependencies"],
        pressure={1: "Normal", 2: "Warning", 4: "Critical"}.get(
            memory.pressure(), "Unavailable"
        ),
        budget_mib=profile["total_mib"],
        budget_bytes=budget,
        last_ready=store.setting("setup_last_ready", None),
    )


def review(store, conn, request, facts=None):
    """Validate choices, itemize files and bind approval to the reviewed cost."""
    facts = facts or overview(store)
    allowed = {
        "variant",
        "intent",
        "draft",
        "workload",
        "context",
        "slots",
        "total_mib",
        "kernel",
        "library",
        "source_folder",
        "download_workers",
        "agent_profile",
    }
    if not isinstance(request, dict) or request.keys() - allowed:
        raise ValueError("Unknown setup option")
    variant = request.get("variant", facts["recommended"])
    paged = variant in facts.get(
        "paged_variants", [paged_model.VARIANT]
    ) and facts.get("paged", False)
    intent = request.get(
        "intent",
        "serve"
        if (variant == RELEASE and facts["native"])
        or (paged and facts["budget_bytes"] >= paged_model.MINIMUM[variant])
        else "download",
    )
    workload = request.get("workload", "agent")
    variants = {v["name"]: v for v in facts["variants"]}
    if (
        not isinstance(variant, str)
        or variant not in variants
        or intent not in ("download", "serve", "verify")
        or not isinstance(workload, str)
        or workload not in WORKLOADS
    ):
        raise ValueError(
            "Choose a catalog snapshot, a setup action and a workload"
        )
    draft = request.get(
        "draft", variant == RELEASE and facts["draft_recommended"]
    )
    if type(draft) is not bool or (
        draft
        and variant != RELEASE
        and not (
            paged
            and variant == paged_model.BALANCED
            and facts.get("paged_metal")
            and facts.get("sparse_rows")
        )
    ):
        raise ValueError(
            "DFlash2 needs MLX Q4 or a supported Metal GGUF package."
        )
    draft_name = paged_model.DRAFT if paged else "DFlash2"
    kernel = request.get("kernel", "auto")
    archives = facts.get("kernels", {})
    if not isinstance(kernel, str) or kernel not in (
        "auto",
        "standard",
        *(["cpu"] if paged and variant == paged_model.VARIANT else []),
        *archives,
    ):
        raise ValueError("Choose a currently available kernel")
    archive = archives.get(kernel)
    agent_profile = request.get("agent_profile", "default")
    if agent_profile not in ("default", "throughput"):
        raise ValueError("Choose a supported agent profile.")
    if agent_profile == "throughput" and (
        not draft or intent != "serve" or paged
    ):
        raise ValueError(
            "The agent throughput profile requires Q4 with DFlash2 and Prepare and start."
        )
    settings = preferences.read(store)
    preset_context, preset_slots = (
        settings["profile"]["context"],
        WORKLOADS[workload],
    )
    total = request.get("total_mib", settings["profile"]["total_mib"])
    ctx, slots = (
        request.get(
            "context",
            min(preset_context, paged_model.MAX_CONTEXT)
            if paged
            else preset_context,
        ),
        request.get("slots", preset_slots),
    )
    if (
        type(ctx) is not int
        or not 128 <= ctx <= 1048576
        or type(slots) is not int
        or not 1 <= slots <= 8
        or type(total) is not int
        or not 0 <= total <= 1048576
    ):
        raise ValueError(
            "Check the context length, slot count and total memory budget"
        )
    physical = facts["host"]["ram_bytes"] or 0
    if total and total * memory.MIB > physical:
        raise ValueError("The requested budget exceeds physical memory")
    budget = min(physical, memory.effective_limit(total, physical))
    spec = variants[variant]
    url = conn.credentials()[0]
    library = (
        model_files.directory(request.get("library", ""))
        if intent != "verify"
        else None
    )
    source_folder = (
        model_files.directory(request.get("source_folder", ""))
        if intent != "verify"
        else None
    )
    download_workers = model_transfer.worker_count(
        request.get("download_workers", model_transfer.DEFAULT_WORKERS)
    )
    receipts = store.setting("setup_file_receipts", {})
    packs = (
        []
        if intent == "verify"
        else [
            model_files.inventory(
                n, receipts, library=library, source_folder=source_folder
            )
            for n in ([variant, draft_name] if draft else [variant])
        ]
    )
    need = sum(p["remaining"] for p in packs)
    weight = spec["weight_bytes"] + (
        sum(
            f["size"]
            for f in model_files.catalog()[draft_name]["files"]
            if f["path"].endswith((".safetensors", ".gguf"))
        )
        if draft
        else 0
    )
    blocks, notes = [], []
    experimental = False
    volumes = {}
    for p in packs:
        if not p["writable"]:
            blocks.append(
                "The selected model library is read-only. Choose a writable folder or reuse a complete snapshot."
            )
        v = volumes.setdefault(
            p["volume"], dict(needed=0, free=p["free_bytes"])
        )
        v["needed"] += p["disk_bytes"]
    if any(v["needed"] > v["free"] for v in volumes.values()):
        blocks.append(
            "The model volume has insufficient free space for these files."
        )
    storage_ready = not blocks
    from urllib.parse import urlsplit

    port = urlsplit(url).port or 80
    listening = runtime.occupied(port)
    selected_reader = None
    if intent == "serve":
        if archive and not draft:
            blocks.append(
                "The compiled M2 Max profile requires its matched DFlash2 draft."
            )
        if paged:
            try:
                selected_reader = paged_model.reader(
                    facts["host"],
                    budget,
                    variant,
                    sparse=facts.get("sparse_rows", False),
                    cpu=kernel == "cpu",
                    draft=(
                        Path(packs[1]["directory"])
                        / model_files.catalog()[draft_name]["files"][0]["path"]
                        if draft
                        else None
                    ),
                )
            except ValueError as exc:
                blocks.append(str(exc))
            if slots != 1 or ctx > paged_model.MAX_CONTEXT:
                blocks.append(
                    "Choose one conversation and at most 16,384 context tokens for disk-backed inference."
                )
            if archive or kernel not in ("auto", "cpu"):
                blocks.append("Select Automatic to use the disk-backed kernel.")
            if selected_reader:
                notes.append(
                    "Exact prompt reuse is limited to one conversation and API key. "
                    "The n-gram table stays on SSD."
                )
        elif spec["name"] != RELEASE:
            blocks.append(
                f"This installation can download {variant}. It has no local serving kernel for that format. Select a supported package to run Qwen on this Mac."
            )
        elif not facts["native"]:
            blocks.append(
                f"MLX Q4 needs the Apple silicon Metal runtime. Detected {facts['host']['arch']} on {facts['host'].get('os', 'an unknown OS')}. Choose Download files only or connect to a running server."
            )
        if not paged and weight >= budget:
            blocks.append(
                f"The weight files need {weight / precision.GIB:.2f} GiB before context and working memory. Your engine budget is {budget / precision.GIB:g} GiB."
            )
        if listening:
            blocks.append(
                "A process already owns this API port. Choose Test running engine to use the current configuration."
            )
        if memory.pressure() == 4:
            blocks.append(
                "macOS reports critical memory pressure. Review again when pressure eases."
            )
        experimental = not blocks and not (
            facts["reference"]
            and draft
            and budget >= PEAK
            and ctx <= config.CONTEXT
        )
        if experimental:
            notes.append(
                "The full serving peak and agent quality for this combination need a local trial."
            )
        if not blocks and not paged:
            notes.append(
                "The native worker keeps the n-gram tables in its mapped weight buffers. A bounded SSD row cache is not available in this build."
            )
    elif intent == "verify" and not listening:
        blocks.append(
            "Start a local evoninfer engine or select Prepare and start."
        )
    if intent == "download":
        notes.append(
            "Download and verify the selected snapshot. The active engine and its settings stay as they are."
        )
    if intent != "verify":
        notes.append(
            "Download bytes include missing tokenizer and configuration files. Existing size matches are checked against pinned digests before use."
        )
    choice = dict(
        variant=variant,
        library=str(library or ""),
        source_folder=str(source_folder or ""),
        download_workers=download_workers,
        kernel=kernel,
        agent_profile=agent_profile,
        intent=intent,
        draft=draft,
        workload=workload,
        context=ctx,
        slots=slots,
        total_mib=total,
    )
    key = dict(
        choice=choice,
        url=url,
        settings=settings["revision"],
        snapshots=[
            (
                p["repository"],
                p["revision"],
                p["directory"],
                p["volume"],
                p["remaining"],
            )
            for p in packs
        ],
        archive=archive,
        native=facts["native"],
        paged=paged,
        reference=facts["reference"],
        budget=budget,
    )
    stamp = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    launch_key = {
        "choice": choice,
        "host": [
            facts["host"].get(k)
            for k in ("os", "arch", "chip", "gpu_cores", "ram_bytes")
        ],
        "budget": budget,
        "kernel": selected_reader.kernel
        if selected_reader
        else archive or spec["reader"],
        "endpoint": url,
        "snapshots": [
            (p["repository"], p["revision"], p["directory"]) for p in packs
        ],
        "max_tokens": min(settings["profile"]["max_tokens"], ctx - 1),
    }
    return dict(
        choice=choice,
        token=stamp,
        settings_revision=settings["revision"],
        launch_fingerprint=hashlib.sha256(
            json.dumps(launch_key, sort_keys=True).encode()
        ).hexdigest(),
        endpoint=url,
        snapshots=packs,
        blocks=blocks,
        download_available=storage_ready and intent == "serve",
        notes=notes,
        experimental=experimental,
        suggested=_recommend(
            facts["variants"],
            facts["native"],
            budget,
            facts["reference"],
            facts["host"]["arch"],
            facts.get("paged", False),
            physical,
            sparse_metal=facts.get("sparse_rows", False)
            and facts.get("paged_metal", False),
        ),
        prefix_disk_bytes=settings["profile"]["disk_mib"] * memory.MIB,
        weights=weight,
        budget=budget,
        paged=paged,
        headroom=budget - (paged_model.MINIMUM[variant] if paged else weight),
        download=need,
        disk_needed=sum(v["needed"] for v in volumes.values()),
        volumes=list(volumes.values()),
        peak=PEAK if variant == RELEASE and draft else None,
        archive=archive,
        kernel=archive["label"]
        if archive
        else "NanoAttention Metal · affine Q4"
        if variant == RELEASE
        else selected_reader.kernel
        if selected_reader
        else spec["reader"],
        listening=listening,
        max_tokens=min(settings["profile"]["max_tokens"], ctx - 1),
    )
