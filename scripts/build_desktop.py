"""Build and verify the standalone Apple silicon client and its disk image."""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "desktop"
NAME = "EvonWork"
VERSION = "0.1.0"


def main():
    """Assemble the local client from the locked Python, npm and Rust graphs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-only", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.exit(
            2, "The distributed client currently targets macOS arm64.\n"
        )
    work = ROOT / ".build/desktop"
    work.mkdir(parents=True, exist_ok=True)
    resources = DESKTOP / "src-tauri/resources"
    resources.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "PATH": os.environ["PATH"]
        + os.pathsep
        + str(Path.home() / ".cargo/bin"),
    }

    def run(cmd, cwd=ROOT):
        subprocess.run([str(i) for i in cmd], cwd=cwd, env=env, check=True)

    from deepseek_harness_runtime import bundled_runtime_path

    # Keep the standalone Node binary and its native helpers outside the one-file
    # Python executable. Studio startup never extracts or launches the agent.
    shutil.copytree(
        bundled_runtime_path().parent, resources / "harness", dirs_exist_ok=True
    )
    # Keep inference in a separate process from the Studio host.
    excluded = [
        "evoninfer.engine",
        "evoninfer.api",
        "evoninfer.vendor",
        "deepseek_harness_runtime",
        "transformers",
        "huggingface_hub",
        "torch",
        "numpy",
        "PIL",
        "pytest",
        "openai",
        "playwright",
        "tkinter",
        "setuptools",
        "IPython",
    ]
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--onefile",
            "--name",
            "evoninfer-client-host",
            "--paths",
            ROOT / "src",
            "--distpath",
            resources,
            "--workpath",
            work / "pyinstaller",
            "--specpath",
            work,
            "--add-data",
            str(ROOT / "src/evoninfer/static") + ":evoninfer/static",
            "--add-data",
            str(ROOT / "src/evoninfer/data") + ":evoninfer/data",
            "--add-data",
            str(ROOT / "src/evoninfer/bot-owner.sh") + ":evoninfer",
            "--add-data",
            str(ROOT / "src/evoninfer/evonbot_ui") + ":evoninfer/evonbot_ui",
            *[
                item
                for module in excluded
                for item in ("--exclude-module", module)
            ],
            ROOT / "scripts/client_host.py",
        ]
    )
    run([resources / "evoninfer-client-host", "selftest"])
    if args.host_only:
        return
    run(
        [
            sys.executable,
            ROOT / "scripts/bundle_setup_engine.py",
            resources,
            work,
        ]
    )
    run([sys.executable, ROOT / "scripts/desktop_licenses.py"])
    run(["npm", "ci", "--no-audit", "--no-fund"], DESKTOP)
    run(
        [
            DESKTOP / "node_modules/.bin/tauri",
            "build",
            "--bundles",
            "app",
            "--",
            "--locked",
        ],
        DESKTOP,
    )
    source = DESKTOP / "src-tauri/target/release/bundle/macos" / (NAME + ".app")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    app = dist / source.name
    run(["/usr/bin/ditto", source, app])
    run(
        ["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", app]
    )
    run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app])
    image = dist / f"{NAME}-{VERSION}-arm64.dmg"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)
        run(["/usr/bin/ditto", app, stage / app.name])
        (stage / "Applications").symlink_to(
            "/Applications", target_is_directory=True
        )
        run(
            [
                "/usr/bin/hdiutil",
                "create",
                "-ov",
                "-format",
                "UDZO",
                "-fs",
                "HFS+",
                "-volname",
                NAME,
                "-srcfolder",
                stage,
                image,
            ]
        )
    run(["/usr/bin/hdiutil", "verify", image])
    image.with_suffix(".dmg.sha256").write_text(
        hashlib.sha256(image.read_bytes()).hexdigest()
        + "  "
        + image.name
        + "\n"
    )
    print(f"Built {app} and {image}")


if __name__ == "__main__":
    main()
