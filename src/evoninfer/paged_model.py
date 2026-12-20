"""Select Qwen4's disk-backed model, prompt shape and finite row cache."""

import dataclasses
from pathlib import Path

from evoninfer import config, startup

VARIANT = "GGUF UD-IQ1_S"
BALANCED = "GGUF UD-IQ2_XXS"
DRAFT = "GGUF DFlash2"
GIB = 1 << 30
MIN_BUDGET = 12 * GIB
MAX_CONTEXT = 16384
BRANCH_MODE = "branch-32k"
COLD_MODE = "cold-32k"
IQ2_MODE = "iq2-32k"
IQ2_COLD_MODE = "iq2-cold-32k"
IQ2_BATCHES = {IQ2_MODE: 256, IQ2_COLD_MODE: 2048}
LONG_BATCHES = {BRANCH_MODE: 512, COLD_MODE: 2048, **IQ2_BATCHES}
LONG_CONTEXT = 32768
KERNEL = "llama.cpp b13104 · disk-mapped IQ1_S"
# A drive can hold several snapshots. Bind the choice to the exact two
# reviewed shards, even for variants sharing the same repository revision.
MINIMUM = {VARIANT: MIN_BUDGET, BALANCED: 16 * GIB}


def long_profile(mode):
    """Return the target weights, minimum engine budget and OS reserve."""
    if mode in IQ2_BATCHES:
        return BALANCED, 24 * GIB, 8 * GIB
    if mode in (BRANCH_MODE, COLD_MODE):
        return VARIANT, MIN_BUDGET, 4 * GIB
    raise ValueError("Unknown 32K reader mode.")


def metal_available(host):
    """A headless VM can report arm64 and an Apple chip without a Metal GPU."""
    return bool(
        host.get("arch") == "arm64"
        and host.get("os", "").startswith("macOS ")
        and (host.get("gpu_cores") or 0) > 0
    )


@dataclasses.dataclass(frozen=True)
class Reader:
    """Validated choices used by both the launch command and diagnostics."""

    variant: str
    metal: bool
    row_mib: int
    microbatch: int
    draft: Path | None = None
    physical_bytes: int = 0
    prefill: str = "auto"

    feedback = None

    @property
    def kernel(self):
        device = "Metal" if self.metal else "CPU"
        storage = f"Splash PLE {self.row_mib} MiB" if self.row_mib else "mmap"
        return f"llama.cpp b13104 · {self.variant} · {device} · {storage}"

    @property
    def checkpoints(self):
        """Keep a near-tail state across tool and receipt turns in the 32K pilot."""
        return 4 if self.prefill == BRANCH_MODE else 2

    def configure(self, argv):
        """Keep PLE on SSD even when every eligible transformer layer is on GPU."""
        argv = list(argv)
        if self.prefill == BRANCH_MODE:
            argv[argv.index("--ctx-checkpoints") + 1] = str(self.checkpoints)
        if self.metal:
            argv[argv.index("--device") + 1] = "MTL0"
            argv[argv.index("--n-gpu-layers") + 1] = "999"
            argv.remove("--cpu-moe")
            argv.extend(["--flash-attn", "on"])
            if self.microbatch > 64:
                argv[argv.index("--batch-size") + 1] = str(
                    max(512, self.microbatch)
                )
                argv[argv.index("--ubatch-size") + 1] = str(self.microbatch)
        if self.draft:
            argv.extend(
                [
                    "--cache-type-k",
                    "q8_0",
                    "--cache-type-v",
                    "q8_0",
                    "--spec-type",
                    "draft-dflash2",
                    "--spec-draft-model",
                    str(self.draft),
                    "--spec-draft-n-max",
                    "7",
                ]
            )
        return argv


class RecirculatingReader(Reader):
    """Replay each position with a residual correction for future tokens."""

    feedback = "serial"

    @property
    def kernel(self):
        return super().kernel + " · Recirculation (experimental)"

    def configure(self, argv):
        flags = super().configure(argv)
        # b13104 needs two logical tokens for its startup rewind probe.
        flags[flags.index("--batch-size") + 1] = "128"
        flags[flags.index("--ubatch-size") + 1] = "1"
        return flags


def capabilities(binary):
    """Read the same build markers for Model setup and local serving."""
    return {
        name: Path(binary).with_name(f"evon-{name}-v1").is_file()
        for name in ("prefill", "compact", "feedback")
    }


@dataclasses.dataclass(frozen=True)
class Prefill:
    """Resolve product defaults independently of an operator's worker limit."""

    persist: bool
    join_tail: bool
    compact: bool
    fused: bool


def prefill_policy(reader, features, disk_mib, *, study=None):
    """Resolve a local choice. Only the benchmark driver supplies study arms."""
    eligible = bool(
        reader
        and reader.variant == VARIANT
        and reader.metal
        and reader.row_mib
        and not reader.draft
        and not reader.feedback
        and features.get("prefill")
    )
    if reader and reader.feedback and not features.get("feedback"):
        raise ValueError("Recirculation requires a patched Metal reader.")
    mode = reader.prefill if reader else "auto"
    if mode in IQ2_BATCHES:
        if (
            study is not None
            or reader.variant != BALANCED
            or not reader.metal
            or reader.row_mib != 64
            or reader.microbatch != LONG_BATCHES[mode]
            or reader.draft
            or reader.feedback
        ):
            raise ValueError(
                f"{mode} requires target-only IQ2_XXS Metal with 64 MiB Splash PLE and a {LONG_BATCHES[mode]}-token microbatch."
            )
        return Prefill(False, False, False, False)
    if mode in LONG_BATCHES:
        if (
            study is not None
            or not eligible
            or reader.row_mib != 64
            or reader.microbatch != LONG_BATCHES[mode]
            or not features.get("compact")
        ):
            raise ValueError(
                f"{mode} requires compact IQ1_S Metal, 64 MiB Splash PLE, "
                f"a {LONG_BATCHES[mode]}-token microbatch and no draft or Recirculation."
            )
        mode = "compact"
    if mode not in ("auto", "compact", "standard"):
        raise ValueError("Choose Automatic, Compact or Standard prefill.")
    if study is None:
        if mode == "compact" and not eligible:
            raise ValueError(
                "Compact prefill requires the patched IQ1_S Metal reader without Recirculation."
            )
        if not eligible or mode == "standard":
            return Prefill(False, False, False, False)
        tiers = config.mac_catalog()["paged_readers"][reader.variant][
            "compact_ram_gib"
        ]
        automatic = mode == "auto" and reader.physical_bytes in {
            n * GIB for n in tiers
        }
        joined = mode == "compact" or automatic
        compact = mode == "compact" or (
            automatic and bool(features.get("compact"))
        )
        persist, fused = joined and disk_mib > 0, False
    else:
        persist = study.persist and disk_mib > 0
        joined, compact, fused = study.join_tail, study.compact, study.fused
    if compact and not features.get("compact"):
        raise ValueError("Compact prefill requires the compact-capable reader")
    if compact and (not joined or fused):
        raise ValueError(
            "Compact prefill requires joined tails and the original gate"
        )
    if (persist or fused or joined) and not eligible:
        raise ValueError(
            "Prefill options require the patched IQ1_S Metal reader without Recirculation"
        )
    return Prefill(persist, joined, compact, fused)


def reader(
    host,
    budget,
    variant,
    *,
    sparse,
    cpu=False,
    draft=None,
    prompt_batch=None,
    recirculation=False,
    prefill="auto",
):
    """Ensure a draft or a higher-precision target cannot bypass admission."""
    if variant not in MINIMUM:
        raise ValueError("Select a supported Qwen4 GGUF variant.")
    minimum = MINIMUM[variant]
    if prefill in IQ2_BATCHES:
        target, minimum, reserve = long_profile(prefill)
        if (
            variant != target
            or draft
            or prompt_batch is not None
            or (host.get("ram_bytes") or 0) - budget < reserve
            or budget < minimum
        ):
            raise startup.Failure(
                5,
                f"{prefill} needs target-only IQ2_XXS with automatic batching, "
                "at least 24 GiB for the engine and 8 GiB outside it.",
            )
    if budget < minimum:
        raise startup.Failure(
            5,
            f"{variant} needs at least {minimum // GIB} GiB of engine memory.",
        )
    if (host.get("ram_bytes") or 0) - budget < 4 * GIB:
        raise startup.Failure(5, "Leave at least 4 GiB for macOS and apps.")
    metal = not cpu and metal_available(host)
    if draft and not metal:
        raise startup.Failure(
            6, "GGUF DFlash2 needs a Metal GPU. Turn off the draft to use CPU."
        )
    if draft and variant != BALANCED:
        raise ValueError(
            "For GGUF DFlash2, select IQ2_XXS. IQ1_S uses target-only decoding."
        )
    if not metal and variant != VARIANT:
        raise startup.Failure(
            3 if cpu else 6, "For CPU-only serving choose GGUF UD-IQ1_S."
        )
    if variant != VARIANT and not sparse:
        raise startup.Failure(
            4, "This weight package needs the EvonWork reader with Splash PLE."
        )
    # The CPU path also serves VMs. Retain its measured small ubatch and
    # mmapped gather when an older reader is installed.
    spec = config.mac_catalog()["paged_readers"][variant]
    rows = spec["row_mib"] if sparse and metal else 0
    if recirculation:
        if (
            prefill != "auto"
            or variant != VARIANT
            or not rows
            or draft
            or prompt_batch is not None
        ):
            raise ValueError(
                "Recirculation requires IQ1_S Metal with Splash PLE, no draft and automatic batching."
            )
        return RecirculatingReader(
            variant, metal, rows, 1, physical_bytes=host["ram_bytes"]
        )
    microbatch = LONG_BATCHES.get(prefill, spec["prompt_batch"]) if rows else 64
    if prompt_batch is not None:
        if (
            not rows
            or type(prompt_batch) is not int
            or prompt_batch not in (128, 256)
            or prompt_batch > microbatch
        ):
            raise ValueError(
                "Select a smaller supported prompt microbatch with Metal and Splash PLE."
            )
        microbatch = prompt_batch
    return Reader(
        variant, metal, rows, microbatch, draft, host["ram_bytes"], prefill
    )


def files(directory, variant=VARIANT):
    """Use the exact shards reviewed by the setup wizard."""
    from evoninfer.model_files import catalog

    if variant not in MINIMUM and variant != DRAFT:
        raise ValueError("Unknown GGUF snapshot.")
    paths = []
    for item in catalog()[variant]["files"]:
        path = Path(directory) / item["path"]
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(
                f"Prepare {variant} in Model setup. Missing or incomplete: {path.name}"
            )
        paths.append(path)
    return sorted(paths)
