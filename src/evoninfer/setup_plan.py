"""Turn explicit workload choices into a reviewable, fixed-revision setup plan."""

import hashlib
import json
from pathlib import Path

from evoninfer import (
    config,
    hardware,
    mac_profiles,
    memory,
    model_files,
    model_transfer,
    paged_model,
    precision,
    preferences,
    setup_scenarios,
    startup,
    weight_channels,
    weight_install,
)
from evoninfer import setup_runtime as runtime

RELEASE = "MLX Q4"
PEAK = 65587053192
WORKLOADS = setup_scenarios.WORKLOADS


def _version(text):
    try:
        return tuple(int(i) for i in (text.split(".") + ["0", "0"])[:3])
    except ValueError:
        return (0, 0, 0)


def _recommend(variants, host, budget, native, paged, sparse, metal_limit):
    """Use the same reviewed constraints for detection and every budget edit."""
    plan = mac_profiles.recommend(
        host,
        budget,
        native=native,
        paged=paged,
        sparse=sparse,
        metal_limit=metal_limit,
    )
    weights = {v["name"]: v["weight_bytes"] for v in variants}
    arch = host["arch"]
    if plan:
        selected = plan["variant"]
        reason = {
            "iq1": "Keep the large n-gram table on SSD and use one conversation. IQ1_S uses the lowest precision.",
            "iq2": "Keep the n-gram table on SSD. IQ2_XXS uses more bits per weight than IQ1_S. Check tool accuracy before relying on it.",
            "q4": "Use affine Q4 directly on Metal. Target-only decoding leaves more room for your apps.",
            "q4-draft": "Use affine Q4 with its matched DFlash2 draft and prefix cache for repeated turns.",
        }[plan["id"]]
        if plan["id"] == "q4-draft" and plan["context"] == 32768:
            reason = (
                "Q4 and DFlash2 fit the 48 GiB planning budget. Start with 32,768 tokens. "
                "The 65,536-token default needs 96 GiB of memory and a 72 GiB engine budget."
            )
    elif (host.get("ram_bytes") or 0) >= 64 * precision.GIB and (
        native or paged
    ):
        selected = RELEASE
        reason = "Keep Q4 precision on this Mac. Check Metal availability and allow at least 36 GiB for the engine and 4 GiB for macOS."
    elif paged:
        selected = paged_model.VARIANT
        reason = "Disk-backed Qwen4 needs 12 GiB for the engine and 4 GiB for macOS and apps. Adjust the limit, download files only or connect to another Mac."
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
        draft_recommended=bool(plan and plan["draft"]),
        hardware_profile=plan,
    )


def overview(store, *, overrides=None):
    """Show all published variants and the evidence for the local recommendation."""
    host = hardware.identity()
    profile = preferences.read(store)["profile"] | (overrides or {})
    physical = host.get("ram_bytes") or 0
    budget = min(
        physical, memory.effective_limit(profile["total_mib"], physical)
    )
    runtime_info = runtime.installation()
    catalog = json.loads((config.DATA / "qwen4-precisions.json").read_text())
    variants = catalog["variants"]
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
    metal_limit = profile["metal_limit_mib"] * memory.MIB
    suggestion = _recommend(
        variants, host, budget, native, paged, sparse, metal_limit
    )
    return dict(
        host=host,
        model=catalog["model"],
        weight_updates=weight_channels.overview(store),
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
        reader_features=runtime_info.get("reader_features", {}),
        adaptive_mma=runtime_info.get("adaptive_mma"),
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
        "weight_release",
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
        "prefix_first_tokens",
        "prompt_batch",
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
    settings = preferences.read(store)
    profile = settings["profile"]
    total = request.get("total_mib", profile["total_mib"])
    if type(total) is not int or not 0 <= total <= 1048576:
        raise ValueError(
            "Check the context length, slot count and total memory budget"
        )
    physical = facts["host"]["ram_bytes"] or 0
    if total and total * memory.MIB > physical:
        raise startup.Failure(5, "The requested budget exceeds physical memory")
    budget = min(physical, memory.effective_limit(total, physical))
    metal_limit = profile["metal_limit_mib"] * memory.MIB
    scenarios = (
        setup_scenarios.options(
            facts, variant, budget, metal_limit, profile["disk_mib"]
        )
        if intent == "serve"
        else []
    )
    # A use case can be requested on its own. Fully specified requests, including
    # restored jobs and manual edits, always keep their reviewed launch settings.
    if "workload" in request and "kernel" not in request:
        for card in scenarios:
            if card["recipe"]["workload"] == workload:
                if card["unavailable"]:
                    raise ValueError(card["unavailable"])
                request = card["recipe"] | request
                break
        else:
            if intent == "serve" and workload in ("repo", "edit"):
                raise ValueError(
                    "Choose a use case available for these weights."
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
    features = facts.get("reader_features", {})
    # An explicit 32K window in Automatic follows the same admission checks
    # as the use-case cards. Keep manual readers and smaller windows intact.
    if (
        facts.get("adaptive_mma")
        and paged
        and kernel == "auto"
        and request.get("context") == paged_model.LONG_CONTEXT
        and request.get("slots", WORKLOADS[workload]) == 1
        and not draft
        and "prompt_batch" not in request
    ):
        task = workload if workload in ("edit", "long") else "repo"
        for card in scenarios:
            recipe = card["recipe"]
            if recipe["workload"] == task and not card["unavailable"]:
                kernel = recipe["kernel"]
                break
    recurrence = kernel == "recirculation"
    if recurrence and not (
        intent == "serve"
        and paged
        and variant == paged_model.VARIANT
        and facts.get("paged_metal")
        and facts.get("sparse_rows")
        and features.get("feedback")
    ):
        raise ValueError(
            "Recirculation needs Prepare and start with a patched IQ1_S Metal reader."
        )
    archives = facts.get("kernels", {})
    if not isinstance(kernel, str) or kernel not in (
        "auto",
        "standard",
        *(
            ["cpu", "compact", "recirculation"]
            if paged and variant == paged_model.VARIANT
            else []
        ),
        *paged_model.LONG_BATCHES,
        *archives,
    ):
        raise ValueError("Choose a currently available kernel")
    long_mode = kernel in paged_model.LONG_BATCHES
    if long_mode and (
        intent != "serve"
        or not paged
        or paged_model.long_profile(kernel)[0] != variant
        or draft
        or "prompt_batch" in request
    ):
        raise ValueError(
            "Choose the matching 32K weight package with automatic batching and no draft."
        )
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
    preset_context, preset_slots = (
        settings["profile"]["context"],
        WORKLOADS[workload],
    )
    ctx, slots = (
        request.get(
            "context",
            paged_model.LONG_CONTEXT
            if long_mode
            else min(preset_context, paged_model.MAX_CONTEXT)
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
    ):
        raise ValueError(
            "Check the context length, slot count and total memory budget"
        )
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
    release = request.get("weight_release", "")
    if not isinstance(release, str):
        raise ValueError("Invalid model release.")
    if release:
        if (
            variant != paged_model.VARIANT
            or draft
            or recurrence
            or kernel == "cpu"
            or intent == "verify"
        ):
            raise ValueError(
                "The IQ1 refit requires IQ1_S without a draft or recirculation. Select the Metal reader."
            )
        packs = [
            weight_install.inventory(
                release, packs[0], receipts, library, source_folder
            )
        ]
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
    blocks, notes, block_reasons = [], [], []
    if release:
        # Stock timings do not qualify an expert refit, even with the same reader.
        for card in scenarios:
            card["reference"] = None
        weight = sum(
            f["bytes"] for f in weight_channels.entry(release)["files"]
        )
        notes.append(
            f"{weight_channels.display_name(release)} is experimental. Original weights are retained. Switch back by choosing Original in Model setup."
        )

    def block(message, reason=3):
        blocks.append(message)
        block_reasons.append(reason)

    experimental = False
    volumes = {}
    for p in packs:
        if not p["writable"]:
            block(
                "The selected model library is read-only. Choose a writable folder or reuse a complete snapshot.",
                9,
            )
        v = volumes.setdefault(
            p["volume"], dict(needed=0, free=p["free_bytes"])
        )
        v["needed"] += p["disk_bytes"]
    if any(v["needed"] > v["free"] for v in volumes.values()):
        block(
            "The model volume has insufficient free space for these files.", 9
        )
    storage_ready = not blocks
    from urllib.parse import urlsplit

    port = urlsplit(url).port or 80
    listening = runtime.occupied(port)
    selected_reader = None
    prefill = None
    admission_blocks = []
    if intent == "serve":
        if archive and not draft:
            block(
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
                    recirculation=recurrence,
                    prefill=kernel
                    if long_mode or kernel in ("standard", "compact")
                    else "auto",
                    prompt_batch=request.get("prompt_batch"),
                    draft=(
                        Path(packs[1]["directory"])
                        / model_files.catalog()[draft_name]["files"][0]["path"]
                        if draft
                        else None
                    ),
                )
                prefill = paged_model.prefill_policy(
                    selected_reader, features, settings["profile"]["disk_mib"]
                )
            except ValueError as exc:
                block(str(exc), getattr(exc, "reason", 3))
            if long_mode:
                if slots != 1 or ctx != paged_model.LONG_CONTEXT:
                    block(
                        "This 32K preset needs one conversation and exactly 32,768 tokens. Select the use case again to reset it."
                    )
                notes.append(
                    "Experimental 32K reader. A new project must process its full prompt before answering."
                )
            elif slots != 1 or ctx > paged_model.MAX_CONTEXT:
                block(
                    "Choose one conversation and at most 16,384 context tokens for disk-backed inference."
                )
            if archive or kernel not in (
                "auto",
                "cpu",
                "standard",
                "compact",
                "recirculation",
                *paged_model.LONG_BATCHES,
            ):
                block("Select Automatic to use the disk-backed kernel.")
            if recurrence:
                notes.append(
                    "Experimental Recirculation replays every prompt and output token. "
                    "Expect slower replies. Quality gains are unverified. Disk prefix reuse is off."
                )
            elif selected_reader:
                notes.append(
                    "The n-gram table stays on SSD. Reuse requires matching prompt tokens and caller identity."
                )
                if prefill and prefill.persist:
                    notes.append(
                        "Work saves private prefix state on this Mac for reuse after restart. "
                        "Set the disk cache limit to zero to disable new snapshots."
                    )
        elif (
            variant == paged_model.BALANCED
            and facts.get("paged")
            and not facts.get("paged_metal")
        ):
            block(
                "IQ2 requires a confirmed Metal GPU. Reopen EvonWork to check again or choose the IQ1_S CPU reader.",
                6,
            )
        elif spec["name"] != RELEASE:
            block(
                f"This installation can download {variant}. It has no local serving kernel for that format. Select a supported package to run Qwen on this Mac.",
                4,
            )
        elif not facts["native"]:
            block(
                f"MLX Q4 needs the Apple silicon Metal runtime. Detected {facts['host']['arch']} on {facts['host'].get('os', 'an unknown OS')}. Choose Download files only or connect to a running server.",
                4,
            )
        if (
            paged
            and selected_reader
            and selected_reader.metal
            and metal_limit
            and metal_limit < budget
        ):
            block(
                "The GGUF reader shares one CPU and GPU limit. Lower the engine limit to the Metal limit or raise the Metal limit in Settings.",
                5,
            )
        if variant == RELEASE and facts["native"] and weight < budget:
            if not paged_model.metal_available(facts["host"]):
                block(
                    "No Metal GPU was detected. Check the graphics device or choose the IQ1_S CPU reader.",
                    6,
                )
            if (
                min(budget, metal_limit or budget) < 36 * precision.GIB
                or physical - budget < 4 * precision.GIB
            ):
                block(
                    "Reserve at least 36 GiB for Q4 working memory and 4 GiB for macOS.",
                    5,
                )
        if not paged and weight >= budget:
            block(
                f"The weight files need {weight / precision.GIB:.2f} GiB before context and working memory. Your engine budget is {budget / precision.GIB:g} GiB.",
                5,
            )
        admission_blocks = list(blocks)
        if listening:
            block(
                "A process already owns this API port. Choose Test running engine to use the current configuration.",
                7,
            )
        if memory.pressure() == 4:
            block(
                "macOS reports critical memory pressure. Review again when pressure eases.",
                8,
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
        block("Start a local evoninfer engine or select Prepare and start.")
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
    if release:
        choice["weight_release"] = release
        experimental = True
        if intent == "serve" and not (
            selected_reader
            and selected_reader.metal
            and selected_reader.row_mib
        ):
            block(
                "This release needs a compatible Metal reader with SSD-backed rows."
            )
    if "prompt_batch" in request:
        batch = request["prompt_batch"]
        if (
            not paged
            or intent != "serve"
            or type(batch) is not int
            or batch not in (128, 256)
        ):
            raise ValueError("Choose a supported GGUF prompt microbatch.")
        choice["prompt_batch"] = batch
    if "prefix_first_tokens" in request:
        prefix = request["prefix_first_tokens"]
        if (
            variant != RELEASE
            or intent != "serve"
            or type(prefix) is not int
            or prefix not in (256, 512, 1024, 2048)
        ):
            raise ValueError("Select a supported Q4 prefix checkpoint.")
        choice["prefix_first_tokens"] = prefix
    suggested = _recommend(
        facts["variants"],
        facts["host"],
        budget,
        facts["native"],
        facts.get("paged", False),
        facts.get("sparse_rows", False),
        metal_limit,
    )
    route = suggested["hardware_profile"]
    provider = (
        route["engine_provider"]
        if route
        and route["variant"] == variant
        and intent == "serve"
        and kernel == "auto"
        and agent_profile == "default"
        and route["draft"] == draft
        else None
    )
    binding = {}
    if (
        kernel == paged_model.COLD_MODE
        and selected_reader
        and prefill
        and facts.get("adaptive_mma")
    ):
        binding["adaptive_mma"] = facts["adaptive_mma"]
        notes.append(
            "At startup, this Mac checks Metal accuracy and speed separately for "
            "1,024 and 2,048 rows. Each size uses the vector path if its check "
            "fails or memory pressure is high. The weights stay the same."
        )
    key = dict(
        **binding,
        engine_provider=provider,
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
        prefill=vars(prefill) if prefill else None,
        native=facts["native"],
        paged=paged,
        reference=facts["reference"],
        budget=budget,
    )
    stamp = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    # A shared download can advance while another profile is under review.
    # Bind the file identities and destinations independently of outstanding
    # bytes. Startup still uses the exact, byte-sensitive token.
    profiles_key = key | {"snapshots": [row[:-1] for row in key["snapshots"]]}
    profile_token = hashlib.sha256(
        json.dumps(profiles_key, sort_keys=True).encode()
    ).hexdigest()
    launch_key = {
        **binding,
        # Existing installations already bind the original reader in "kernel".
        # Only a new specialization needs an additional identity to invalidate
        # a previous trial. Preserve verified v0.7 startup fingerprints.
        **(
            {"engine_provider": provider}
            if provider not in (None, "nanoattention-metal", "llama-cpp")
            else {}
        ),
        "choice": choice,
        **(
            {"prefill": key["prefill"]}
            if prefill and any(vars(prefill).values())
            else {}
        ),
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
            (
                p["repository"],
                p["revision"],
                p.get("install_target", p["directory"]),
            )
            for p in packs
        ],
        "max_tokens": min(settings["profile"]["max_tokens"], ctx - 1),
    }
    use_case = setup_scenarios.selected(scenarios, choice)
    # Keep the selected use case when changing packages. Re-evaluate its
    # kernel and limits for the destination instead of copying source settings.
    switch_recipes = {}
    if use_case:
        for target in (RELEASE, *facts.get("paged_variants", [])):
            for card in setup_scenarios.options(
                facts, target, budget, metal_limit, profile["disk_mib"]
            ):
                if (
                    not card["unavailable"]
                    and card["recipe"]["workload"] == workload
                ):
                    switch_recipes[target] = card["recipe"]
    return dict(
        choice=choice,
        scenarios=scenarios,
        switch_recipes=switch_recipes,
        use_case=use_case,
        prefill=key["prefill"],
        tool_reference=mac_profiles.tool_reference(variant, draft)
        if intent == "serve"
        and not blocks
        and not release
        and not archive
        and not recurrence
        and not long_mode
        and "prompt_batch" not in choice
        and "prefix_first_tokens" not in choice
        and agent_profile == "default"
        and (
            not paged
            or (
                selected_reader
                and selected_reader.metal
                and selected_reader.row_mib
            )
        )
        else None,
        token=stamp,
        profile_token=profile_token,
        settings_revision=settings["revision"],
        launch_fingerprint=hashlib.sha256(
            json.dumps(launch_key, sort_keys=True).encode()
        ).hexdigest(),
        endpoint=url,
        snapshots=packs,
        blocks=blocks,
        block_reasons=block_reasons,
        block_codes=[startup.code(reason) for reason in block_reasons],
        admission_blocks=admission_blocks,
        storage_ready=storage_ready,
        download_available=storage_ready and intent == "serve",
        notes=notes,
        experimental=experimental,
        suggested=suggested,
        engine_provider=provider,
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
