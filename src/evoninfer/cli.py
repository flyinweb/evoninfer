"""Command-line entry points for the local inference server and Studio clients."""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

from evoninfer import config, datasets
from evoninfer.client import NoRedirect, endpoint
from evoninfer.store import Store


def _serve(server, before_close=None):
    stop = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    server.timeout = 0.5
    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        server.server_close()
        if before_close:
            before_close()


def _console(args):
    from evoninfer.studio import StudioServer

    server = StudioServer(args.port, args.api_url, args.allow_code_tests)
    url = server.launch_url()
    if args.desktop:
        print(json.dumps({"launch_url": url}), flush=True)
    else:
        print("Open Studio at " + url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
    _serve(server)


def _open(port):
    path = config.state_dir() / f"console-{port}.json"
    if not path.is_file():
        raise ValueError(
            "Studio is not running on that port. Start evoninfer console first."
        )
    credential = json.loads(path.read_text())["credential"]
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/tickets",
        method="POST",
        data=b"",
        headers={"Authorization": "Bearer " + credential},
    )
    client = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), NoRedirect()
    )
    with client.open(request, timeout=3) as response:
        url = json.load(response)["launch_url"]
    print(url, flush=True)
    webbrowser.open(url)


def _inference(args):
    from evoninfer import preferences
    from evoninfer.api import create_server
    from evoninfer.engine.load import create
    from evoninfer.hardware import identity
    from evoninfer.instance import model_lease
    from evoninfer.memory import MIB, MemoryGuard, effective_limit, footprint

    store = Store()
    profile = preferences.launch(store, args)
    with model_lease(config.model_path("target")):
        os.environ["EVONINFER_ENGINE_OWNER_PID"] = str(os.getpid())
        backend = create(
            profile["context"],
            profile["max_tokens"],
            profile["effort"],
            profile["slots"],
        )
        total = effective_limit(profile["total_mib"], identity()["ram_bytes"])
        remaining = max(1, (total - (footprint(os.getpid()) or 0)) // MIB - 256)
        os.environ["EVONINFER_METAL_LIMIT_MIB"] = str(
            min(remaining, profile["metal_limit_mib"] or remaining)
        )
        guard = MemoryGuard(backend, total, profile["idle_seconds"])
        guard.weight_bytes = sum(
            p.stat().st_size
            for role in ("target", "draft")
            for p in config.model_path(role).glob("*.safetensors")
        )
        backend.guard = guard
        try:
            server = create_server(
                profile["port"], backend, config.api_key(), store
            )
            backend.profile = profile
            url = f"http://127.0.0.1:{server.server_port}/v1"
            store.set("local_endpoint", url)
            print(
                json.dumps(
                    {"state": "ready", "base_url": url, "model": config.MODEL}
                ),
                flush=True,
            )
            _serve(server)
        finally:
            backend.gate.shutdown()
            guard.close()
            backend.abort()
            backend.gate.wait_idle(5)
            backend.close()


def _doctor():
    import platform

    facts = {
        "platform": platform.system() + " " + platform.machine(),
        "python": sys.version.split()[0],
        "state": str(config.state_dir()),
        "native_binary": (config.build_dir() / "native/bin/nano").is_file(),
        "admission_library": config.native_library().is_file(),
        "target": (
            config.model_path("target") / "model.safetensors.index.json"
        ).is_file(),
        "draft": (config.model_path("draft") / "model.safetensors").is_file(),
        "pi": bool(shutil.which("pi")),
    }
    print(json.dumps(facts, indent=2))
    if not facts["native_binary"] or not facts["admission_library"]:
        print(
            "Build the native engine with make native on an Apple silicon Mac."
        )
    if not facts["target"] or not facts["draft"]:
        print(
            "Fetch pinned weights with evoninfer models fetch, or set NANO_TARGET_DIR and NANO_DRAFT_DIR."
        )


def _fetch():
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ValueError(
            "Run uv sync --extra inference to install the model downloader"
        ) from exc
    for role, (repo, revision) in config.MODEL_FILES.items():
        snapshot_download(
            repo_id=repo,
            revision=revision,
            local_dir=config.model_path(role),
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
        )
        print(f"Verified snapshot downloaded for {role} at {revision}")


def _pi(args):
    binary = shutil.which("pi")
    if not binary:
        raise ValueError(
            "Install Pi first: npm install -g @earendil-works/pi-coding-agent"
        )
    url = endpoint(
        args.api_url
        or config.configured_api_url()
        or Store().setting("local_endpoint", "http://127.0.0.1:18767/v1")
    )
    if url.startswith("https://") and not config.explicit_api_key():
        raise ValueError("Set the remote endpoint's API credential first")
    directory = config.state_dir() / "pi"
    directory.mkdir(exist_ok=True, mode=0o700)
    data = json.loads((config.DATA / "pi-models.json").read_text())
    data["providers"]["evoninfer"]["baseUrl"] = url
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", dir=directory, delete=False
    ) as f:
        json.dump(data, f)
    os.replace(f.name, directory / "models.json")
    extra = args.args[1:] if args.args[:1] == ["--"] else args.args
    return subprocess.run(
        [
            binary,
            "--provider",
            "evoninfer",
            "--model",
            config.MODEL,
            *extra,
        ],
        env={
            **os.environ,
            "PI_CODING_AGENT_DIR": str(directory),
            "EVONINFER_API_KEY": config.api_key(),
        },
    ).returncode


def _selftest():
    checks = json.loads((config.DATA / "manifest.json").read_text())
    for rel, sha in checks.items():
        if hashlib.sha256((config.DATA / rel).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Fixture integrity failure: {rel}")
    print(
        f"Verified {len(checks)} bundled fixture files across {len(datasets.BUILTIN)} datasets."
    )


def main(argv=None):
    """Run the selected command and report actionable failures to stderr."""
    parser = argparse.ArgumentParser(
        prog="evoninfer",
        description="Local agent inference and evaluation studio",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    p = cmds.add_parser("console", help="Open Studio in a browser")
    p.add_argument("--port", type=int, default=config.STUDIO_PORT)
    p.add_argument("--api-url")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--allow-code-tests", action="store_true")
    p.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    p = cmds.add_parser(
        "open", help="Open a fresh login link for running Studio"
    )
    p.add_argument("--port", type=int, default=config.STUDIO_PORT)
    p = cmds.add_parser("serve", help="Start the native inference API")
    p.add_argument("--port", type=int)
    p.add_argument("--context", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--slots", type=int, choices=range(1, 9))
    p.add_argument(
        "--hot-mib", type=int, help="Hot prefix capacity in MiB, 0 for adaptive"
    )
    p.add_argument(
        "--disk-mib", type=int, help="Disk prefix capacity in MiB, 0 to disable"
    )
    p.add_argument(
        "--total-mib",
        type=int,
        help="Total engine memory budget in MiB, 0 for 75% of RAM",
    )
    p.add_argument(
        "--idle-seconds",
        type=int,
        help="Unload idle weights after this many seconds, 0 to keep resident",
    )
    p.add_argument(
        "--metal-limit-mib",
        type=int,
        help="Engine Metal buffer ceiling in MiB, 0 for device policy",
    )
    p.add_argument(
        "--prefix-first-tokens",
        type=int,
        choices=(256, 512, 1024, 2048),
        help="Size of the first scoped prefix checkpoint. Later checkpoints return to 2,048-token boundaries.",
    )
    p.add_argument("--effort", choices=["off", "low", "high", "xhigh"])
    cmds.add_parser("doctor", help="Inspect local setup")
    cmds.add_parser("selftest", help="Verify the bundled datasets offline")
    cmds.add_parser(
        "key", help="Print the local API credential for an authorized client"
    )
    cmds.add_parser(
        "models", help="Download the pinned target and draft checkpoints"
    ).add_argument("action", choices=["fetch"])
    p = cmds.add_parser("datasets", help="List, export or import datasets")
    p.add_argument(
        "action",
        choices=["list", "export", "import"],
        nargs="?",
        default="list",
    )
    p.add_argument("value", nargs="?")
    p = cmds.add_parser("run", help="Score a dataset on the selected API")
    p.add_argument("dataset")
    p.add_argument("--limit", type=int)
    p.add_argument("--api-url")
    p.add_argument(
        "--effort", choices=["off", "low", "high", "xhigh"], default="off"
    )
    p.add_argument("--allow-code-tests", action="store_true")
    p = cmds.add_parser(
        "pi", help="Run Pi with an isolated local provider profile"
    )
    p.add_argument("--api-url")
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "console":
            _console(args)
        elif args.cmd == "open":
            _open(args.port)
        elif args.cmd == "serve":
            _inference(args)
        elif args.cmd == "doctor":
            _doctor()
        elif args.cmd == "selftest":
            _selftest()
        elif args.cmd == "key":
            print(config.api_key())
        elif args.cmd == "models":
            _fetch()
        elif args.cmd == "pi":
            return _pi(args)
        elif args.cmd == "datasets":
            store = Store()
            if args.action == "list":
                print(json.dumps(datasets.catalog(store), indent=2))
            elif not args.value:
                raise ValueError(
                    "Supply a dataset ID for export or a JSON file for import"
                )
            elif args.action == "export":
                print(json.dumps(datasets.get(store, args.value), indent=2))
            else:
                file = Path(args.value)
                if file.stat().st_size > 512 * 1024:
                    raise ValueError("Dataset import exceeds 512 KiB")
                store.import_set(
                    datasets.validate(json.loads(file.read_text()))
                )
        else:
            from evoninfer.evaluation import Runs

            store = Store()
            url = endpoint(
                args.api_url
                or config.configured_api_url()
                or store.setting("local_endpoint", "http://127.0.0.1:18767/v1")
            )
            if url.startswith("https://") and not config.explicit_api_key():
                raise ValueError(
                    "Set a dedicated credential for the remote endpoint"
                )
            runs = Runs(store, url, config.api_key(), args.allow_code_tests)
            key = runs.start(args.dataset, args.limit, args.effort)
            try:
                runs.thread.join()
            except KeyboardInterrupt:
                runs.cancel(key)
                runs.thread.join()
            result = store.get("runs", key)
            print(json.dumps(result, indent=2))
            return 0 if result["passed"] == result["total"] else 1
    except (ValueError, OSError, KeyError) as exc:
        print(f"evoninfer: {exc}", file=sys.stderr)
        return 2
    return 0
