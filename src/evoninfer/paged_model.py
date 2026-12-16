"""Select Qwen4's disk-backed model, prompt shape and finite row cache."""

import dataclasses
from pathlib import Path

VARIANT = "GGUF UD-IQ1_S"
BALANCED = "GGUF UD-IQ2_XXS"
DRAFT = "GGUF DFlash2"
GIB = 1 << 30
MIN_BUDGET = 12 * GIB
MAX_CONTEXT = 16384
KERNEL = "llama.cpp b13104 · disk-mapped IQ1_S"
# A drive can hold several snapshots. Bind the choice to the exact two
# reviewed shards, even for variants sharing the same repository revision.
MINIMUM = {VARIANT: MIN_BUDGET, BALANCED: 16 * GIB}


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

    @property
    def kernel(self):
        device = "Metal" if self.metal else "CPU"
        storage = f"Splash PLE {self.row_mib} MiB" if self.row_mib else "mmap"
        return f"llama.cpp b13104 · {self.variant} · {device} · {storage}"

    def configure(self, argv):
        """Keep PLE on SSD even when every eligible transformer layer is on GPU."""
        argv = list(argv)
        if self.metal:
            argv[argv.index("--device") + 1] = "MTL0"
            argv[argv.index("--n-gpu-layers") + 1] = "999"
            argv.remove("--cpu-moe")
            argv.extend(["--flash-attn", "on"])
            if self.microbatch > 64:
                argv[argv.index("--batch-size") + 1] = "512"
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


def reader(
    host, budget, variant, *, sparse, cpu=False, draft=None, prompt_batch=None
):
    """Ensure a draft or a higher-precision target cannot bypass admission."""
    if variant not in MINIMUM:
        raise ValueError("Select a supported Qwen4 GGUF variant.")
    minimum = MINIMUM[variant]
    if budget < minimum:
        raise ValueError(
            f"{variant} needs at least {minimum // GIB} GiB of engine memory."
        )
    if (host.get("ram_bytes") or 0) - budget < 4 * GIB:
        raise ValueError("Leave at least 4 GiB for macOS and apps.")
    metal = not cpu and metal_available(host)
    if draft and not metal:
        raise ValueError(
            "GGUF DFlash2 needs a Metal GPU. Turn off the draft to use CPU."
        )
    if draft and variant != BALANCED:
        raise ValueError(
            "For GGUF DFlash2, select IQ2_XXS. IQ1_S uses target-only decoding."
        )
    if not metal and variant != VARIANT:
        raise ValueError("For CPU-only serving choose GGUF UD-IQ1_S.")
    if variant != VARIANT and not sparse:
        raise ValueError(
            "This weight package needs the EvonWork reader with Splash PLE."
        )
    # The CPU path also serves VMs. Retain its measured small ubatch and
    # mmapped gather when an older reader is installed.
    rows = 64 if sparse and metal else 0
    microbatch = 256 if variant == BALANCED else 512 if rows else 64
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
    return Reader(variant, metal, rows, microbatch, draft)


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
