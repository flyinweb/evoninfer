"""Stage the locked EvonBot plugin tree and a relocatable signing-compatible Node."""

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import bundle_work_plugins
from deepseek_harness_runtime import bundled_runtime_path
from desktop_download import verified_download

NODE_VERSION = "24.22.2"
NODE_SHA256 = "aa9549349e47dffaa42dcf95d6e06ade8c4bdafc980979883b88767670df385a"
SDK_NAME = "deepseek-harness-sdk-runtime-macos-arm64"
LAUNCHER = """#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
exec "$root/bin/node" "$root/node/runtime-bootstrap.mjs" "$@"
"""


def bundle(work):
    """Keep the preset and addon versions from the exact arm64 SDK wheel."""
    sdk = bundled_runtime_path()
    name = f"node-v{NODE_VERSION}-darwin-arm64"
    archive = verified_download(
        work,
        name + ".tar.gz",
        f"https://nodejs.org/dist/v{NODE_VERSION}/{name}.tar.gz",
        NODE_SHA256,
    )
    with tempfile.TemporaryDirectory(dir=work) as folder:
        stage = Path(folder) / "harness"
        stage.mkdir()
        unpack = Path(__file__).with_name("unpack_bot_runtime.cjs").resolve()
        env = dict(
            os.environ,
            NODE_OPTIONS="--require=" + json.dumps(str(unpack)),
            EVONWORK_RUNTIME_DESTINATION=str(stage.resolve()),
        )
        subprocess.run([sdk, "--version"], env=env, check=True)
        (stage / "bin").mkdir()
        with tarfile.open(archive, "r:gz") as package:
            for rel in ("bin/node", "LICENSE"):
                with (
                    package.extractfile(name + "/" + rel) as src,
                    (stage / rel).open("wb") as out,
                ):
                    shutil.copyfileobj(src, out)
        (stage / "bin/node").chmod(0o755)
        shutil.copytree(sdk.parent / "macos-arm64", stage / "macos-arm64")
        for suffix in ("rg", "spawn-helper"):
            shutil.copy2(
                sdk.with_name(SDK_NAME + "-" + suffix),
                stage / (SDK_NAME + "-" + suffix),
            )
        (stage / "bin/rg").symlink_to("../" + SDK_NAME + "-rg")
        pty_helper = (
            stage
            / "node/node_modules/node-pty/prebuilds/darwin-arm64/spawn-helper"
        )
        if not pty_helper.exists():
            pty_helper.symlink_to(
                os.path.relpath(
                    stage / (SDK_NAME + "-spawn-helper"), pty_helper.parent
                )
            )
        launcher = stage / "evonbot"
        launcher.write_text(LAUNCHER)
        launcher.chmod(0o755)
        bundle_work_plugins.bundle(work, stage)
        destination = work / "harness"
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(stage, destination)
