"""Build and verify the standalone Apple silicon client and its disk image."""

import argparse
import atexit
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import desktop_updates
import sign_desktop
from desktop_download import digest

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "desktop"
NAME = "EvonWork"
VERSION = "0.9.0"


def bundle_engine(work, env, run, *, distribution):
    """Keep the signed client on the portable worker built from this checkout."""
    expected = {}
    if distribution:
        build = ROOT / ".build/portable"
        # The developer build may still contain an older worker. Compile and
        # package with the same absolute path, even with a caller override.
        env["EVONINFER_BUILD"] = str(build)
        run([sys.executable, ROOT / "scripts/build_native.py", "--portable"])
        for path in (
            "native/bin/nano",
            "fusion/release/libnano_inferd_core.dylib",
        ):
            expected[path] = digest(build / path)
    run([sys.executable, ROOT / "scripts/bundle_setup_engine.py", work, work])
    for path, checksum in expected.items():
        if digest(work / "local-engine/libexec" / path) != checksum:
            raise ValueError(
                f"Staged engine differs from the portable build: {path}"
            )


def main():
    """Assemble the local client from the locked Python, npm and Rust graphs."""
    import bundle_bot_runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument(
        "--developer-id",
        help="Developer ID Application certificate hash, full name or auto",
    )
    parser.add_argument(
        "--notary-profile", help="Name of a stored notarytool keychain profile"
    )
    parser.add_argument(
        "--notary-keychain",
        type=Path,
        help="Keychain file containing the notarytool profile",
    )
    args = parser.parse_args()
    if (
        bool(args.developer_id) != bool(args.notary_profile)
        or args.host_only
        and args.developer_id
    ):
        parser.error(
            "The distribution build requires both --developer-id and --notary-profile"
        )

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.exit(
            2, "The distributed client currently targets macOS arm64.\n"
        )
    identity = (
        sign_desktop.select_identity(args.developer_id)
        if args.developer_id
        else None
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

    kit = None
    if identity:
        kit = desktop_updates.sdk(work)
        atexit.register(shutil.rmtree, kit, ignore_errors=True)
        env["EVONWORK_SPARKLE_DIR"] = str(kit)

    # Keep inference in a separate process from the Studio host.
    excluded = [
        "evoninfer.engine.host",
        "evoninfer.engine.sessions",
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
            *(["--codesign-identity", identity] if identity else []),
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
    bundle_bot_runtime.bundle(work)
    bundle_engine(work, env, run, distribution=bool(identity))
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
    if identity:
        dist /= "distribution"
    dist.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dist) as tmp:
        stage = Path(tmp)
        volume = stage / "volume"
        volume.mkdir()
        app = volume / source.name
        run(["/usr/bin/ditto", source, app])
        run(
            [
                "/usr/bin/ditto",
                work / "harness",
                app / "Contents/Resources/harness",
            ]
        )
        # Copy the complete runtime tree with its native permissions and links.
        run(
            [
                "/usr/bin/ditto",
                work / "local-engine",
                app / "Contents/Resources/local-engine",
            ]
        )
        if identity:
            desktop_updates.configure(app, kit, run)
            sign_desktop.sign_app(app, identity, stage, run)
        else:
            run(
                [
                    "/usr/bin/codesign",
                    "--force",
                    "--sign",
                    "-",
                    "--timestamp=none",
                    app,
                ]
            )
            run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app])
        run(
            [
                sys.executable,
                ROOT / "scripts/check_desktop_runtime.py",
                app / "Contents/Resources",
            ]
        )
        (volume / "Applications").symlink_to(
            "/Applications", target_is_directory=True
        )
        image = (
            stage
            / f"{NAME}-{desktop_updates.RELEASE if identity else VERSION}-arm64.dmg"
        )
        run(
            [
                "/usr/bin/hdiutil",
                "create",
                "-format",
                "UDZO",
                "-fs",
                "HFS+",
                "-volname",
                NAME,
                "-srcfolder",
                volume,
                image,
            ]
        )
        run(["/usr/bin/hdiutil", "verify", image])
        if identity:
            submission = sign_desktop.notarize(
                image, identity, args.notary_profile, run, args.notary_keychain
            )
            print(f"Apple accepted submission {submission}")
        with image.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checksum = image.with_suffix(".dmg.sha256")
        checksum.write_text(f"{digest}  {image.name}\n")
        destination = dist / app.name
        backup = stage / "previous.app"
        if destination.exists():
            destination.rename(backup)
        try:
            app.rename(destination)
        except OSError:
            if backup.exists():
                backup.rename(destination)
            raise
        image.replace(dist / image.name)
        checksum.replace(dist / checksum.name)
        print(f"Built {destination} and {dist / image.name}")


if __name__ == "__main__":
    main()
