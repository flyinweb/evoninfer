"""Serve the frozen four-lane profile using the Python runtime installed with EvonWork."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    """Check the measured hardware and all runtime inputs before taking the model lease."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18767)
    p.add_argument(
        "--group-ready-prefix",
        action="store_true",
        help="Enable the final single-submission research candidate.",
    )
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("Choose a local port between 1 and 65535.")
    root = Path(__file__).resolve().parent
    meta = json.loads((root / "identity.json").read_bytes())
    sys.path[:0] = [str(root / "source/src"), str(root / "source/scripts")]
    from experiments import private_http_queues, verified_argument

    from evoninfer import hardware
    from evoninfer.cli import main as serve

    if (
        hardware.identity() != meta["hardware"]
        or hardware.os_build() != "25G83"
    ):
        p.error(
            "This frozen Metal archive requires the 38-core, 96 GiB M2 Max on macOS build 25G83."
        )
    build = root / "runtime"
    for name, expected in meta["files"].items():
        with (build / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                p.error("The release runtime input changed: " + name)
    for name in list(os.environ):
        if name.startswith("EVON_M2_"):
            del os.environ[name]
    os.environ.update(
        EVONINFER_BUILD=str(build),
        EVON_M2_EIGHT_PATH="vector",
        EVON_M2_BOUNDED_SHORT="1",
        EVON_M2_SHARD_LAYOUT="0",
        EVON_READY_PREFIX=str(int(args.group_ready_prefix)),
        EVON_VERIFY_READINESS="1",
    )
    verified_argument.install()
    private_http_queues.install(owner_warmup=True)
    return serve(
        [
            "serve",
            "--port",
            str(args.port),
            "--slots",
            "8",
            "--context",
            "16384",
            "--qwen4-m2max-bundle",
            str(build / "bundle"),
            "--agent-profile",
            "throughput",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
