"""Reviewed local execution providers shared by planning and actual startup."""

import dataclasses
import os
from collections.abc import Callable

from evoninfer import config, paged_model
from evoninfer.memory import MIB, MemoryGuard, effective_limit, footprint


@dataclasses.dataclass(frozen=True)
class Device:
    """Inputs to a provider probe. Chip names alone never enable instructions."""

    host: dict
    budget: int
    native: bool
    paged: bool
    sparse: bool

    @property
    def metal(self):
        return paged_model.metal_available(self.host)


@dataclasses.dataclass(frozen=True)
class Provider:
    """A reviewed adapter can own one hardware tier or span several."""

    name: str
    variants: tuple[str, ...]
    probe: Callable[[Device, str], bool]
    build: Callable
    describe: Callable[[Device, dict], str]


def _native_available(device, variant):
    return device.native and device.metal


def _paged_available(device, variant):
    return device.paged and (
        variant == paged_model.VARIANT or (device.sparse and device.metal)
    )


def _paged_label(device, profile):
    if not device.metal:
        return "CPU"
    return "Metal + Splash PLE" if device.sparse else "Metal"


def _native_label(device, profile):
    return "Metal + DFlash2" if profile["draft"] else "Metal"


def _build_paged(args, profile, host, total):
    physical = host["ram_bytes"]
    from evoninfer.engine import gguf

    if not physical or physical - total < 4 << 30:
        raise ValueError(
            "Leave 4 GiB for macOS and apps. On a 16 GB Mac use a 12 GiB engine limit."
        )
    if args.qwen4_m2max_bundle or args.agent_profile != "default":
        raise ValueError("Select Automatic for disk-backed Qwen4 inference.")
    variant = getattr(args, "gguf_variant", None) or paged_model.VARIANT
    release = getattr(args, "gguf_release", None)
    if release:
        from pathlib import Path

        from evoninfer import frozen_pack, weight_channels

        weight_channels.entry(release)
        if variant != paged_model.VARIANT or Path(args.gguf).name != release:
            raise ValueError("The IQ1 release does not match the model folder.")
        model = Path(args.gguf) / frozen_pack.FIRST
    else:
        model, _ = paged_model.files(args.gguf, variant)
    binary = config.paged_dir(config.build_dir()) / "llama-server"
    draft = None
    if getattr(args, "gguf_draft", None):
        if args.no_draft:
            raise ValueError("Choose either a GGUF draft or --no-draft.")
        (draft,) = paged_model.files(args.gguf_draft, paged_model.DRAFT)
    reader = paged_model.reader(
        host,
        total,
        variant,
        sparse=binary.with_name("evon-ple-v1").is_file(),
        cpu=getattr(args, "gguf_cpu", False),
        prompt_batch=getattr(args, "gguf_prompt_batch", None),
        recirculation=getattr(args, "gguf_recirculation", False),
        prefill=getattr(args, "gguf_prefill", None) or "auto",
        draft=draft,
    )
    limit = profile["metal_limit_mib"] * (1 << 20)
    if reader.metal and limit and limit < total:
        raise ValueError(
            "For Metal GGUF, lower the engine limit to the Metal limit or raise the Metal limit."
        )
    if release and (
        not reader.metal or not reader.row_mib or reader.feedback or draft
    ):
        raise ValueError(
            "Signed IQ1 needs Metal with sparse rows and no draft or recirculation."
        )
    if release:
        from evoninfer.engine.signed_iq1 import SignedIQ1

        backend = SignedIQ1(binary, model, profile, total, reader=reader)
        backend.weight_release = release
    else:
        backend = gguf.GgufBackend(binary, model, profile, total, reader=reader)
    guard = MemoryGuard(
        backend,
        total,
        profile["idle_seconds"],
        startup_cache_bytes=reader.row_mib * MIB,
    )
    guard.weight_bytes = model.stat().st_size + (
        draft.stat().st_size if draft else 0
    )
    backend.guard = guard
    backend.profile = dict(
        profile,
        dflash=bool(draft),
        agent_profile="default",
        verified_snapshots=getattr(args, "verified_snapshots", []),
        kernel=reader.kernel,
        disk_backed=True,
        engine_limit_bytes=total,
        prefix_requested=backend.prefix_requested,
        gguf_variant=variant,
        weight_release=release,
        ple_cache_mib=reader.row_mib,
        prompt_microbatch=reader.microbatch,
        recirculation=bool(reader.feedback),
        compact_prefill=backend.compact,
        recurrent_checkpoints=reader.checkpoints,
        experimental_window=reader.prefill in paged_model.LONG_BATCHES,
        joined_tail=backend.join_tail,
        persistent_prefix=backend.store is not None,
    )
    return backend


def _build_native(args, profile, host, total):
    from evoninfer.engine.load import create

    backend = create(
        profile["context"],
        profile["max_tokens"],
        profile["effort"],
        profile["slots"],
        not args.no_draft,
    )
    remaining = max(1, (total - (footprint(os.getpid()) or 0)) // MIB - 256)
    os.environ["EVONINFER_METAL_LIMIT_MIB"] = str(
        min(remaining, profile["metal_limit_mib"] or remaining)
    )
    weight_bytes = sum(
        p.stat().st_size
        for role in (("target",) if args.no_draft else ("target", "draft"))
        for p in config.model_path(role).glob("*.safetensors")
    )
    guard = MemoryGuard(backend, total, profile["idle_seconds"])
    guard.weight_bytes = weight_bytes
    backend.guard = guard
    backend.adaptive_draft = (
        not args.no_draft
        and args.agent_profile == "default"
        and not args.qwen4_m2max_bundle
        and getattr(args, "automatic_draft_policy", False)
    )
    backend.profile = dict(
        profile,
        adaptive_draft=backend.adaptive_draft,
        draft_missing=getattr(args, "draft_missing", False),
        engine_limit_bytes=total,
        dflash=not args.no_draft,
        agent_profile=args.agent_profile,
        verified_snapshots=getattr(args, "verified_snapshots", []),
        kernel="Qwen4 M2 Max Metal archive"
        if args.qwen4_m2max_bundle
        else "NanoAttention Metal · affine Q4",
    )
    return backend


NATIVE = Provider(
    "nanoattention-metal",
    ("MLX Q4",),
    _native_available,
    _build_native,
    _native_label,
)
PAGED = Provider(
    "llama-cpp",
    (paged_model.VARIANT, paged_model.BALANCED),
    _paged_available,
    _build_paged,
    _paged_label,
)

# Only compiled-in adapters may launch code. A route is ordered by reviewed
# quality, then latency on equivalent tasks. Probe before importing a runtime.
REGISTRY = {p.name: p for p in (NATIVE, PAGED)}
ROUTES = {
    "q4-draft": (NATIVE.name,),
    "q4": (NATIVE.name,),
    "iq2": (PAGED.name,),
    "iq1": (PAGED.name,),
}


def select(profile, device):
    """Resolve a profile independently of the file format or engine name."""
    for key in ROUTES[profile["id"]]:
        provider = REGISTRY[key]
        variant = profile["variant"]
        if variant in provider.variants and provider.probe(device, variant):
            return provider
    return None


def build(args, profile):
    """Recheck the hardware and exact variant before allocating the worker."""
    from evoninfer import hardware

    host = hardware.identity()
    total = effective_limit(profile["total_mib"], host["ram_bytes"])
    gguf = bool(getattr(args, "gguf", None))
    variant = (
        (getattr(args, "gguf_variant", None) or paged_model.VARIANT)
        if gguf
        else "MLX Q4"
    )
    key = getattr(args, "engine_provider", None)
    if key is None:
        # A manual path has no automatic recommendation. Its reader owns
        # file, device, budget and CPU-fallback validation.
        provider = PAGED if gguf else NATIVE
    else:
        provider = REGISTRY.get(key)
        if not provider or variant not in provider.variants:
            raise ValueError(
                "The planned engine does not support the selected weights."
            )
        reader = config.paged_dir(config.build_dir())
        device = Device(
            host,
            min(total, profile["metal_limit_mib"] * MIB or total),
            (config.build_dir() / "native/bin/nano").is_file(),
            (reader / "llama-server").is_file(),
            (reader / "evon-ple-v1").is_file(),
        )
        if not provider.probe(device, variant):
            raise ValueError(
                "The selected engine is no longer available on this Mac. Review Model setup."
            )
    backend = provider.build(args, profile, host, total)
    backend.profile["engine_provider"] = provider.name
    return backend
