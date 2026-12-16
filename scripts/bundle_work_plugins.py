"""Install the pinned browser and build EvonWork's native permission owner."""

import json
import plistlib
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from configure_work_harness import configure, replace
from desktop_download import digest, verified_download

ROOT = Path(__file__).resolve().parents[1]
CUA = "@deepseek-ai/dsh-experimental-cua-macos"
CUA_VERSION = "0.2.2-rc.2"
CUA_SHA = "3a78e2b55d719974a7f472e3fd15b3a15a9289359f2d0e7347817508250847ee"
HELPER_ID = "app.evoninfer.studio.computer-use"
HELPER_NAME = "EvonWork Computer Use"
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


def signed_helper(modules, *, distribution=False):
    """Check the selected bundle. Public builds must match the enclosing app's team."""
    root = modules / CUA / "native/bin/darwin-arm64"
    generation = json.loads((root / "current.json").read_bytes())["bundle"]
    if not re.fullmatch("[0-9a-f]{64}", generation):
        raise ValueError("Invalid Computer Use helper receipt")
    helper = root / generation / (HELPER_NAME + ".app")
    requirement = f'identifier "{HELPER_ID}"'
    if distribution:
        app = next(p for p in modules.parents if p.suffix == ".app")
        info = subprocess.run(
            ["/usr/bin/codesign", "-dv", app],
            capture_output=True,
            text=True,
            check=True,
        )
        team = re.search(r"^TeamIdentifier=([A-Z0-9]{10})$", info.stderr, re.M)
        if not team:
            raise ValueError("A distribution requires the signed Mac client")
        requirement += (
            f' and anchor apple generic and certificate leaf[subject.OU] = "{team[1]}"'
            " and certificate leaf[field.1.2.840.113635.100.6.1.13] exists"
        )
    subprocess.run(
        [
            "/usr/bin/codesign",
            "--verify",
            "--deep",
            "--strict",
            "-R=" + requirement,
            helper,
        ],
        check=True,
    )
    return helper


def build_helper(cache, provider):
    """Build the pinned Swift provider with host-only macOS permission prompts."""
    output = provider / "native/bin/darwin-arm64"
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        root = Path(scratch)
        extract_package(
            cache, CUA, CUA_VERSION, CUA_SHA, "package/native", root
        )
        sources = root / "Sources/CuaNative"
        # Keep the AX object on its actor in Swift 6.2. Inline the synchronous
        # WindowGeometry.resolve sequence, including both ownership checks.
        replace(
            sources / "AXWorker.swift",
            "window = try WindowGeometry.resolve(owner: identity, windowID: enclosing.id) { try ax().bounds(enclosing.element) }",
            """let before = try NativePlatform.ownedWindow(identity.pid, enclosing.id)
                let accessibilityBounds = try ax().bounds(enclosing.element)
                try NativePlatform.verify(identity)
                window = try NativePlatform.ownedWindow(identity.pid, enclosing.id)
                try WindowGeometry.validate(before: before.bounds, after: window.bounds, accessibility: accessibilityBounds)""",
        )
        # The stock request opens Settings and a drag panel. Keep its status,
        # launch, app policy and separate openPermissionSettings path intact.
        coordinator = sources / "RequestCoordinator.swift"
        start = "            let text = try PermissionGuideText("
        end = '        } else if request.method == "openPermissionSettings" {'
        original = coordinator.read_text()
        replace(
            coordinator,
            original[original.index(start) : original.index(end)],
            '            try WorkPermissionRequest.prompt(params.string("permission"))\n'
            "            result = permissions.status()\n",
        )
        replace(
            sources / "StandaloneApplication.swift",
            '"DeepSeek Harness/Computer Use"',
            '"EvonWork/Computer Use"',
        )
        binary = root / "dsh-cua-native"
        subprocess.run(
            [
                "/usr/bin/xcrun",
                "--sdk",
                "macosx",
                "swiftc",
                "-O",
                "-parse-as-library",
                "-swift-version",
                "6",
                "-module-name",
                "CuaNative",
                "-target",
                "arm64-apple-macosx14.0",
                "-o",
                binary,
                *sorted(sources.glob("*.swift")),
                ROOT / "desktop/work-permissions.swift",
            ],
            check=True,
        )
        generation = digest(binary)
        app = output / generation / (HELPER_NAME + ".app")
        contents = app / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Resources").mkdir()
        shutil.copy2(binary, contents / "MacOS" / binary.name)
        shutil.copy2(
            ROOT / "desktop/src-tauri/icons/icon.icns", contents / "Resources"
        )
        shutil.copy2(root / "LICENSE.cua-driver", contents / "Resources")
        info = plistlib.loads((root / "Info.plist").read_bytes())
        info.update(
            CFBundleIdentifier=HELPER_ID,
            CFBundleName=HELPER_NAME,
            CFBundleDisplayName=HELPER_NAME,
            CFBundleIconFile="icon.icns",
        )
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        subprocess.run(
            [
                "/usr/bin/codesign",
                "--force",
                "--sign",
                "-",
                "--options",
                "runtime",
                app,
            ],
            check=True,
        )
        (output / "current.json").write_text(json.dumps({"bundle": generation}))
    replace(
        provider / "lib/index.js",
        '"DSH Computer Use.app"',
        f'"{HELPER_NAME}.app"',
    )


def bundle(cache, harness):
    """Stage the native headless browser and a verifiable Computer Use helper."""
    modules = harness / "node/node_modules"
    provider = modules / CUA
    if (
        json.loads((provider / "package.json").read_bytes())["version"]
        != CUA_VERSION
    ):
        raise ValueError("The Computer Use helper and Work runtime must match")
    build_helper(cache, provider)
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
