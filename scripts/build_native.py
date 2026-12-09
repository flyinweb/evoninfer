"""Build the pinned native engine and its in-process inferd library."""

import argparse
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORTABLE_MACOS = "15.0"


def main():
    """Build exactly the engine consumed by evoninfer serve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run native tests and Lean verification",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Build for baseline arm64 on macOS 15 in .build/portable",
    )
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.exit(
            2,
            "Native inference requires an Apple silicon Mac. Studio works without it.\n",
        )
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(
        (
            env["PATH"],
            str(Path.home() / ".cargo/bin"),
            str(Path.home() / ".elan/bin"),
        )
    )
    for tool in ("zig", "cargo", "xcrun", "lake"):
        if not shutil.which(tool, path=env["PATH"]):
            parser.exit(
                2,
                f"Missing {tool}. See docs/development.md for the pinned toolchain.\n",
            )

    def run(cmd, cwd=ROOT):
        subprocess.run(cmd, cwd=cwd, env=env, check=True)

    default_build = ROOT / ".build"
    target_options = []
    if args.portable:
        default_build /= "portable"
        env["MACOSX_DEPLOYMENT_TARGET"] = PORTABLE_MACOS
        target_options = [
            f"-Dtarget=aarch64-macos.{PORTABLE_MACOS}",
            "-Dcpu=baseline",
        ]
    build = Path(
        env.get("EVONINFER_BUILD", env.get("NANOAGENT_BUILD", default_build))
    ).resolve()
    env["CARGO_TARGET_DIR"] = str(build / "fusion")
    manifest = ROOT / "native/fusion/Cargo.toml"
    run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--manifest-path",
            str(manifest),
        ]
    )
    if args.test:
        run(["cargo", "test", "--locked", "--manifest-path", str(manifest)])
    options = [
        "-Doptimize=ReleaseFast",
        *target_options,
        "-Dinferd-core=" + str(build / "fusion/release/libnano_inferd_core.a"),
        "--prefix",
        str(build / "native"),
        "--summary",
        "all",
    ]
    run(["zig", "build", "nano", *options], ROOT / "native/nanoattention")
    if args.test:
        run(
            ["zig", "build", "test-mega", *options],
            ROOT / "native/nanoattention",
        )


if __name__ == "__main__":
    main()
