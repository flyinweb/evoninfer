"""Build the Mac client's relocatable, offline inference environment."""

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from desktop_download import digest, verified_download
from package_engine import ROOT, package

PYTHON_BUILD = "20260414"
PYTHON_VERSION = "3.12.13"
PYTHON_ASSET = f"cpython-{PYTHON_VERSION}%2B{PYTHON_BUILD}-aarch64-apple-darwin-pgo%2Blto-full.tar.zst"
PYTHON_SHA256 = (
    "612b1af85f33fe57351c0e8e40677c95d9ef63774c1f13ae8054c59c785a84ca"
)
STDLIB = "lib/python3.12"


def install_gguf(stage, work, temp):
    """Install the pinned, offline arm64 reader and its versioned dylinks."""
    name = "llama-b13104-bin-macos-arm64.tar.gz"
    archive = verified_download(
        work,
        name,
        f"https://github.com/ggml-org/llama.cpp/releases/download/b13104/{name}",
        "559333ba5472d4fad64994eb354db987545db9347bb1cf30948b400c6effd009",
    )
    with tarfile.open(archive) as bundle:
        bundle.extractall(temp, filter="data")
    root = temp / "llama-b13104"
    destination = stage / "libexec/llama"
    destination.mkdir(parents=True)
    for path in root.iterdir():
        if path.name in {
            "llama-server",
            "LICENSE",
            "libllama-server-impl.dylib",
        } or (path.suffix == ".dylib" and "-impl." not in path.name):
            shutil.copy2(path, destination / path.name, follow_symlinks=False)


def python_archive(work):
    """Return the pinned CPython distribution and its redistribution notices."""
    return verified_download(
        work,
        f"cpython-{PYTHON_VERSION}-arm64-full.tar.zst",
        f"https://github.com/astral-sh/python-build-standalone/releases/download/{PYTHON_BUILD}/{PYTHON_ASSET}",
        PYTHON_SHA256,
    )


def install_runtime(stage, work, temp):
    """Install only the portable runtime and hash-locked inference wheels."""
    # macOS bsdtar reads zstd. The archive also includes compiler inputs which
    # the installed app never uses. Preserve upstream redistribution notices.
    subprocess.run(
        [
            "/usr/bin/tar",
            "-xf",
            python_archive(work),
            "-C",
            temp,
            "--exclude",
            "*/site-packages/*",
            "--exclude",
            "*/ensurepip/*",
            "--exclude",
            "*/idlelib/*",
            "--exclude",
            "*/tkinter/*",
            "--exclude",
            "*/_tkinter*.so",
            "--exclude",
            "*/config-3.12-darwin/*",
            "python/install/bin/python3.12",
            "python/install/lib/libpython3.12.dylib",
            f"python/install/{STDLIB}",
            "python/licenses",
            "python/PYTHON.json",
        ],
        check=True,
    )
    runtime = stage / "python"
    (temp / "python/install").rename(runtime)
    notices = stage / "licenses/cpython-build"
    (temp / "python/licenses").rename(notices)
    (temp / "python/PYTHON.json").rename(notices / "PYTHON.json")
    for alias in ("python", "python3"):
        (runtime / "bin" / alias).symlink_to("python3.12")
    site = runtime / STDLIB / "site-packages"
    site.mkdir(exist_ok=True)
    requirements = temp / "inference-requirements.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-default-groups",
            "--extra",
            "inference",
            "--no-emit-project",
            "--no-header",
            "--no-annotate",
            "--output-file",
            requirements,
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            runtime / "bin/python3.12",
            "--target",
            site,
            "--require-hashes",
            "--no-deps",
            "--only-binary",
            ":all:",
            "--link-mode",
            "copy",
            "-r",
            requirements,
        ],
        check=True,
    )
    # Wheel console scripts contain build-machine shebangs. The app only
    # imports these packages and supplies its own relocatable CLI.
    shutil.rmtree(site / "bin", ignore_errors=True)
    for cache in site.rglob("__pycache__"):
        shutil.rmtree(cache)
    (site / "evoninfer-engine.pth").write_text("../../../../src\n")
    requirements.rename(notices.parent / "inference-requirements.txt")


def bundle(resources, work):
    """Stage the same engine used in the standalone CLI with offline Python."""
    archive = work / "setup-engine.tar.gz"
    package(archive)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        temp = Path(folder)
        with tarfile.open(archive) as pkg:
            pkg.extractall(temp, filter="data")
        (stage,) = temp.iterdir()
        install_runtime(stage, work, temp)
        install_gguf(stage, work, temp)
        (stage / "START-HERE.txt").write_text(
            "EvonWork includes its Python, Metal and disk-backed CPU runtimes. Open Server → Model setup "
            "to choose, download or verify local weights. From this folder run "
            "./evoninfer selftest to check the bundled evaluation datasets.\n"
        )
        shutil.copyfile(stage / "START-HERE.txt", stage / "README.md")
        manifest = stage / "SHA256SUMS"
        with manifest.open("w") as out:
            for path in sorted(stage.rglob("*")):
                if path.is_file() and path != manifest:
                    out.write(
                        f"{digest(path)}  {path.relative_to(stage).as_posix()}\n"
                    )
        destination = resources / "local-engine"
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(stage, destination)


if __name__ == "__main__":
    bundle(Path(sys.argv[1]), Path(sys.argv[2]))
