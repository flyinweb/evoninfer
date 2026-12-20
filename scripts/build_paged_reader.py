"""Build the private, offline Qwen4 reader and its in-process Splash PLE store."""

import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from desktop_download import verified_download

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "native/evon-ple"
UPSTREAM = "60caf033b86575d49e4f8455c4f793d60fab9217"
SOURCE_SHA256 = (
    "91c53f969cbfde1e5348151f476cd7d961183f735e9cd36289fb41b9456c4a06"
)


def build_reader(
    work, temp, *, metal_patch=None, common_patch=None, server_patch=None
):
    """Compile the verified b13104 source with embedded Metal and local rpaths."""
    archive = verified_download(
        work,
        f"llama-{UPSTREAM}.tar.gz",
        f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{UPSTREAM}",
        SOURCE_SHA256,
    )
    with tarfile.open(archive) as bundle:
        bundle.extractall(temp, filter="data")
    source = temp / f"llama.cpp-{UPSTREAM}"
    out = temp / "evon-reader"
    for patch in (
        "llama-b13104.patch",
        "bundled-backends.patch",
        "agent-anchor.patch",
        "prompt-lookahead.patch",
        "recirculation.patch",
        "expert-counters.patch",
        "expert-residency.patch",
        "prefill.patch",
    ):
        subprocess.run(
            ["/usr/bin/patch", "-p1", "-f", "-i", OVERLAY / patch],
            cwd=source,
            check=True,
        )
    overlays = [
        p for p in (metal_patch, common_patch, server_patch) if p is not None
    ]
    if len(overlays) > 1:
        raise ValueError("Only one isolated library can be rebuilt at a time")
    if overlays:
        subprocess.run(
            ["/usr/bin/patch", "-p1", "-f", "-i", overlays[0]],
            cwd=source,
            check=True,
        )
    # These tools are build dependencies only. The client needs neither.
    cmake = [
        "uv",
        "run",
        "--no-project",
        "--with",
        "cmake==4.5.1",
        "--with",
        "ninja==1.13.2",
        "cmake",
    ]
    subprocess.run(
        [
            *cmake,
            "-G",
            "Ninja",
            "-S",
            source,
            "-B",
            out,
            f"-DEVON_PLE_DIR={OVERLAY}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3",
            "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_NATIVE=OFF",
            # Do not require the M2's int8 matrix instructions on M1 Macs.
            "-DGGML_BACKEND_DL=ON",
            "-DGGML_CPU_ALL_VARIANTS=ON",
            "-DGGML_METAL=ON",
            "-DGGML_METAL_EMBED_LIBRARY=ON",
            "-DGGML_OPENMP=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_UI=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_TOOLS=ON",
            "-DLLAMA_BUILD_APP=OFF",
            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
            "-DCMAKE_INSTALL_RPATH=@loader_path",
        ],
        check=True,
    )
    target = "ggml-metal" if metal_patch is not None else "llama-server"
    if common_patch is not None:
        target = "llama-common"
    if server_patch is not None:
        target = "llama-server-impl"
    jobs = "4" if common_patch is not None or server_patch is not None else "6"
    subprocess.run(
        [*cmake, "--build", out, "--target", target, "--parallel", jobs],
        check=True,
    )
    binary = out / "bin"
    if server_patch is not None:
        return binary / "libllama-server-impl.dylib"
    if common_patch is not None:
        return binary / "libllama-common.1.1.1.dylib"
    if metal_patch is not None:
        return binary / "libggml-metal.so"
    shutil.copy2(source / "LICENSE", binary / "LICENSE")
    shutil.copy2(OVERLAY / "splash/LICENSE", binary / "LICENSE-Splash")
    (binary / "evon-ple-v1").write_text(UPSTREAM + "\n")
    (binary / "evon-feedback-v1").write_text(UPSTREAM + "\n")
    (binary / "evon-compact-v1").write_text(UPSTREAM + "\n")
    (binary / "evon-prefill-v1").write_text(UPSTREAM + "\n")
    (binary / "evon-experts-v1").write_text(UPSTREAM + "\n")
    return binary


def install_gguf(stage, work, temp):
    """Copy only the reader and the dylibs it loads in the private directory."""
    root = build_reader(work, temp)
    destination = stage / "libexec/llama"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as workdir:
        new = Path(workdir) / "reader"
        new.mkdir()
        for path in root.iterdir():
            if path.name in {
                "llama-server",
                "LICENSE",
                "LICENSE-Splash",
                "evon-ple-v1",
                "evon-feedback-v1",
                "evon-experts-v1",
                "evon-prefill-v1",
                "evon-compact-v1",
                "libllama-server-impl.dylib",
            } or (
                path.suffix in (".dylib", ".so") and "-impl." not in path.name
            ):
                shutil.copy2(path, new / path.name, follow_symlinks=False)
        for module in (
            "cpu-apple_m1",
            "cpu-apple_m2_m3",
            "cpu-apple_m4",
            "metal",
        ):
            if not (new / f"libggml-{module}.so").is_file():
                raise ValueError(f"Missing packaged GGML module: {module}")
        backup = Path(workdir) / "previous"
        if destination.exists() or destination.is_symlink():
            destination.rename(backup)
        try:
            new.rename(destination)
        except OSError:
            if backup.exists() or backup.is_symlink():
                backup.rename(destination)
            raise


if __name__ == "__main__":
    work = ROOT / ".build/reader"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as staging:
        install_gguf(work, work, Path(staging))
