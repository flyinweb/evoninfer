"""Measure the website's reference workload from a signed, read-only release DMG."""

import argparse
import contextlib
import json
import os
import plistlib
import secrets
import socket
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import recurrent_agent
from compare_local import server
from desktop_download import digest
from score_agent_trials import REFERENCE, pool_trials

from evoninfer import hardware, model_files
from evoninfer.benchmark import measure
from evoninfer.client import Client
from evoninfer.connection import Connection

ROOT = Path(__file__).resolve().parents[1]


def utc():
    """Return a UTC timestamp suitable for the published benchmark ledger."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextlib.contextmanager
def mounted(image, directory):
    """Run only the engine taken from the verified, immutable release image."""
    subprocess.run(["xcrun", "stapler", "validate", image], check=True)
    subprocess.run(
        [
            "hdiutil",
            "attach",
            "-readonly",
            "-nobrowse",
            "-mountpoint",
            directory,
            image,
        ],
        check=True,
    )
    try:
        app = directory / "EvonWork.app"
        subprocess.run(
            [
                "codesign",
                "--verify",
                "--strict",
                "-R",
                '=anchor apple generic and certificate leaf[subject.OU] = "9G82U8LM4Y" and identifier "app.evoninfer.studio"',
                app,
            ],
            check=True,
        )
        subprocess.run(
            ["codesign", "--verify", "--deep", "--strict", app], check=True
        )
        yield app / "Contents/Resources/local-engine"
    finally:
        subprocess.run(["hdiutil", "detach", directory], check=True)


@contextlib.contextmanager
def serving(engine, target, draft, home, options=()):
    """Run the exact bundled engine in an isolated home until the caller finishes."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    key = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{port}/v1"
    env = dict(
        HOME=str(home),
        PATH="/usr/bin:/bin:/usr/sbin:/sbin",
        LANG="en_US.UTF-8",
        HF_HUB_OFFLINE="1",
        EVONINFER_HOME=str(home / ".evoninfer"),
        EVONINFER_API_KEY=key,
        NANO_TARGET_DIR=str(target),
        NANO_DRAFT_DIR=str(draft),
    )
    with server(
        [
            engine / "evoninfer",
            "serve",
            "--port",
            str(port),
            *options,
        ],
        env,
        home / "service.log",
    ) as child:
        deadline = time.monotonic() + 75
        while True:
            try:
                Connection(url, key).request("/v1/models", timeout=2)
                break
            except ConnectionError:
                if child.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(
                        "The packaged engine did not become ready"
                    ) from None
                time.sleep(0.3)
        yield Connection(url, key)


def trial(engine, target, draft, seed, home, *, recurrent=False):
    """Start an isolated packaged engine, warm once, grade every requested case."""
    options = ["--context", "16384"]
    if recurrent:
        options.extend(
            ["--max-tokens", "4096", "--effort", "low", "--slots", "8"]
        )
    with serving(engine, target, draft, home, options) as connection:
        url, key = connection.credentials()
        if recurrent:
            warm = measure(url, key, seed + 100, 1, 1, 160)
            if warm["passed"] != 1:
                raise ValueError(
                    f"Two-turn JSON warmup failed before recurrent seed {seed}"
                )
            return recurrent_agent.measure(
                url,
                seed,
                16,
                "low",
                hint_width=32,
                warmup=1,
                compact=True,
                capture=True,
                api_key=key,
            )
        Client(url, key, "benchmark-warmup", effort="off").turn(
            [{"role": "user", "content": "Reply only with 42."}], cap=32
        )
        return measure(url, key, seed, 8, 4, 160)


def main():
    """Write one case-level measurement atomically after all seeds finish."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("image", "target", "draft", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--workload", choices=("ci", "recurrent"), default="ci")
    args = parser.parse_args()
    recurrent = args.workload == "recurrent"
    image = args.image.resolve()
    platform = hardware.identity()
    if (platform["chip"], platform["gpu_cores"], platform["ram_bytes"]) != (
        "Apple M2 Max",
        38,
        96 << 30,
    ):
        parser.error(
            "Use the reference 38-core GPU / 96 GiB M2 Max for the published comparison"
        )
    started = utc()
    reference = json.loads(REFERENCE.read_text())
    with (
        tempfile.TemporaryDirectory() as volume,
        mounted(image, Path(volume)) as engine,
    ):
        info = plistlib.loads((engine.parents[1] / "Info.plist").read_bytes())
        if (
            info.get("EvonSourceCommit") != args.source
            or "v" + info["CFBundleShortVersionString"] != args.tag
        ):
            # Preview 1 predates the embedded release revision. Its published bytes are immutable.
            if (args.tag, args.source, digest(image)) != (
                "v0.1.0-preview.1",
                "938ca3ebd9e00d3e0a353ef8db26295de4f852e1",
                "02e1431acc8cda0d43e1150c7d45dd3de31bda318cc8d3f4c347690683fb283c",
            ):
                parser.error(
                    "The signed app's release identity differs from the requested tag or commit"
                )
        native = digest(engine / "libexec/native/bin/nano")
        locks = json.loads(
            (engine / "src/evoninfer/data/setup-files.json").read_text()
        )
        revisions = {}
        for name, directory in (
            ("MLX Q4", args.target),
            ("DFlash2", args.draft),
        ):
            for entry in locks[name]["files"]:
                model_files.verify_file(
                    directory / entry["path"], entry, lambda: None
                )
            revisions[name] = locks[name]["revision"]
        trials = []
        seeds = (
            (2609, 2610)
            if recurrent
            else [control["seed"] for control in reference["trials"]]
        )
        for seed in seeds:
            with tempfile.TemporaryDirectory() as home:
                result = trial(
                    engine,
                    args.target.resolve(),
                    args.draft.resolve(),
                    seed,
                    Path(home),
                    recurrent=recurrent,
                )
            trials.append(result)
            count = result["requested_jobs" if recurrent else "jobs"]
            seconds = result["elapsed_s" if recurrent else "wall_s"]
            print(
                f"Seed {seed} completed {result['passed']}/{count} in {seconds:.2f}s",
                flush=True,
            )
        if not recurrent:
            pool_trials(trials, reference)
    record = {
        "schema": 1,
        "tag": args.tag,
        "source": args.source,
        "image": image.name,
        "bytes": image.stat().st_size,
        "sha256": digest(image),
        "worker_sha256": native,
        "started_at": started,
        "completed_at": utc(),
        "hardware": platform,
        "revisions": revisions,
        "protocol": "recurrent-single-v1" if recurrent else "ci-four-client-v1",
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=args.output.parent, delete=False
    ) as out:
        json.dump(record, out, indent=2, allow_nan=False)
        out.write("\n")
    os.replace(out.name, args.output)


if __name__ == "__main__":
    main()
