"""Install the pinned browser tools and the original signed Computer Use helper."""

import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

from desktop_download import verified_download

ROOT = Path(__file__).resolve().parents[1]
CUA = "@deepseek-ai/dsh-experimental-cua-macos"
CUA_VERSION = "0.2.2-rc.2"
CUA_SHA = "3a78e2b55d719974a7f472e3fd15b3a15a9289359f2d0e7347817508250847ee"
CUA_REQUIREMENT = (
    'anchor apple generic and identifier "com.deepseek.harness.computer-use" '
    'and certificate leaf[subject.OU] = "NAN929V4UM"'
)
PLAYWRIGHT_VERSION = "1.66.0-alpha-2026-12-10"
BROWSER_PACKAGES = (
    (
        "@playwright/mcp",
        "0.0.87",
        "f5edce9e8ec1bc03bf6450f2923fba1749e4ce9681969a3426a721fcb7fa3033",
    ),
    (
        "playwright",
        PLAYWRIGHT_VERSION,
        "8d783bbf329087a36d56608bdc9271e0b78ea9816569f88af3cbf145a7153e0c",
    ),
    (
        "playwright-core",
        PLAYWRIGHT_VERSION,
        "fed0d4e44b6381507d35b68212f3de445c8b1a2d764de83337c8a01404e13075",
    ),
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
    """Keep browser dependencies private to the plugin and preserve the helper signature."""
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
    for package, version, checksum in BROWSER_PACKAGES:
        target = plugin / "node_modules" / package
        extract_package(cache, package, version, checksum, "package", target)
        info = json.loads((target / "package.json").read_bytes())
        if (info["name"], info["version"]) != (package, version):
            raise ValueError(
                "The packaged Playwright dependency differs from its lock"
            )
