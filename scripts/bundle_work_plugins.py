"""Install the pinned browser tools and the original signed Computer Use helper."""

import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from configure_work_harness import configure
from desktop_download import verified_download

ROOT = Path(__file__).resolve().parents[1]
CUA = "@deepseek-ai/dsh-experimental-cua-macos"
CUA_VERSION = "0.2.2-rc.2"
CUA_SHA = "3a78e2b55d719974a7f472e3fd15b3a15a9289359f2d0e7347817508250847ee"
CUA_REQUIREMENT = (
    'anchor apple generic and identifier "com.deepseek.harness.computer-use" '
    'and certificate leaf[subject.OU] = "NAN929V4UM"'
)
LIGHTPANDA_VERSION = "1.0.8"
LIGHTPANDA_COMMIT = "dc2af9568ce3860c927df39872cf098c0b3f7cc9"
LIGHTPANDA_SHA = (
    "578eb55965017feace732b29dbdab4071cddaadb2b6c45e38a0b86421044f774"
)
LIGHTPANDA_SOURCE_SHA = (
    "0dd982a36acd7943d5dd9084cd7c8691c7ee2e5b70166dc87debf9aef09eb114"
)


def extract_package(cache, package, version, checksum, prefix, destination):
    """Extract regular files from a locked registry artifact into a new stage."""
    name = f"{package.split('/')[-1]}-{version}.tgz"
    archive = verified_download(
        cache, name, f"https://registry.npmjs.org/{package}/-/{name}", checksum
    )
    with tarfile.open(archive, "r:gz") as tar:
        for entry in tar:
            path = PurePosixPath(entry.name)
            if not path.is_relative_to(prefix) or entry.isdir():
                continue
            relative = path.relative_to(prefix)
            if not entry.isfile() or ".." in relative.parts:
                raise ValueError(f"Unexpected entry in {name}: {entry.name}")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(entry) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
            target.chmod(0o755 if entry.mode & 0o111 else 0o644)


def signed_helper(modules):
    """Resolve and verify the native app selected by the upstream arm64 receipt."""
    root = modules / CUA / "native/bin/darwin-arm64"
    generation = json.loads((root / "current.json").read_bytes())["bundle"]
    if not re.fullmatch("[0-9a-f]{64}", generation):
        raise ValueError("Invalid Computer Use helper receipt")
    helper = root / generation / "DSH Computer Use.app"
    subprocess.run(
        [
            "codesign",
            "--verify",
            "--deep",
            "--strict",
            "-R=" + CUA_REQUIREMENT,
            helper,
        ],
        check=True,
    )
    return helper


def bundle(cache, harness):
    """Stage a native headless browser and preserve the Mac helper signature."""
    modules = harness / "node/node_modules"
    provider = modules / CUA
    if (
        json.loads((provider / "package.json").read_bytes())["version"]
        != CUA_VERSION
    ):
        raise ValueError("The Computer Use helper and Work runtime must match")
    prefix = "native/bin/darwin-arm64"
    extract_package(
        cache, CUA, CUA_VERSION, CUA_SHA, "package/" + prefix, provider / prefix
    )
    for notice in ("LICENSE.cua-driver", "LICENSE.computer-use-icon"):
        if not (provider / "native" / notice).is_file():
            extract_package(
                cache,
                CUA,
                CUA_VERSION,
                CUA_SHA,
                "package/native/" + notice,
                provider / "native" / notice,
            )
    signed_helper(modules)
    plugin = modules / "@evoninfer/work-browser"
    shutil.copytree(ROOT / "desktop/work-browser", plugin)
    configure(modules)
    native = verified_download(
        cache,
        f"lightpanda-{LIGHTPANDA_VERSION}-arm64",
        f"https://github.com/lightpanda-io/browser/releases/download/{LIGHTPANDA_VERSION}/lightpanda-aarch64-macos",
        LIGHTPANDA_SHA,
    )
    (plugin / "bin").mkdir()
    executable = plugin / "bin/lightpanda"
    shutil.copyfile(native, executable)
    executable.chmod(0o755)
    source = verified_download(
        cache,
        f"lightpanda-{LIGHTPANDA_VERSION}-source.tar.gz",
        f"https://codeload.github.com/lightpanda-io/browser/tar.gz/{LIGHTPANDA_COMMIT}",
        LIGHTPANDA_SOURCE_SHA,
    )
    upstream = plugin / "upstream"
    upstream.mkdir()
    # Ship the source and build instructions for the exact separate native program.
    shutil.copyfile(source, upstream / source.name)
    with tarfile.open(source, "r:gz") as tar:
        (upstream / "Lightpanda-LICENSE").write_bytes(
            tar.extractfile(f"browser-{LIGHTPANDA_COMMIT}/LICENSE").read()
        )
