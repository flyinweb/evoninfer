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

from nanoagent import config, datasets
from nanoagent.client import NoRedirect, endpoint
from nanoagent.store import Store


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
    from nanoagent.studio import StudioServer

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
            "Studio is not running on that port. Start nanoagent console first."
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
    from nanoagent.api import create_server
    from nanoagent.engine.load import create

    store = Store()
    backend = create(args.context, args.max_tokens, args.effort, args.slots)
    server = create_server(args.port, backend, config.api_key(), store)
    url = f"http://127.0.0.1:{server.server_port}/v1"
    store.set("local_endpoint", url)
    print(
        json.dumps({"state": "ready", "base_url": url, "model": config.MODEL}),
        flush=True,
    )
    _serve(server, backend.close)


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
            "Fetch pinned weights with nanoagent models fetch, or set NANO_TARGET_DIR and NANO_DRAFT_DIR."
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
        or os.environ.get("NANOAGENT_API_URL")
        or Store().setting("local_endpoint", "http://127.0.0.1:18767/v1")
    )
    if url.startswith("https://") and not os.environ.get(
        "NANOATTENTION_API_KEY"
    ):
        raise ValueError("Set the remote endpoint's API credential first")
    directory = config.state_dir() / "pi"
    directory.mkdir(exist_ok=True, mode=0o700)
    data = json.loads((config.DATA / "pi-models.json").read_text())
    data["providers"]["nanoattention"]["baseUrl"] = url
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
            "nanoattention",
            "--model",
            config.MODEL,
            *extra,
        ],
        env={
            **os.environ,
            "PI_CODING_AGENT_DIR": str(directory),
            "NANOATTENTION_API_KEY": config.api_key(),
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
        prog="nanoagent",
        description="Local agent inference and evaluation studio",
    )
    parser.add_argument("--version", action="version", version="0.1.0")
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
    p.add_argument("--port", type=int, default=config.API_PORT)
    p.add_argument("--context", type=int, default=config.CONTEXT)
    p.add_argument("--max-tokens", type=int, default=config.MAX_OUTPUT)
    p.add_argument("--slots", type=int, choices=range(1, 9), default=8)
    p.add_argument(
        "--effort", choices=["off", "low", "high", "xhigh"], default="low"
    )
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
            from nanoagent.evaluation import Runs

            store = Store()
            url = endpoint(
                args.api_url
                or os.environ.get("NANOAGENT_API_URL")
                or store.setting("local_endpoint", "http://127.0.0.1:18767/v1")
            )
            if url.startswith("https://") and not os.environ.get(
                "NANOATTENTION_API_KEY"
            ):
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
        print(f"nanoagent: {exc}", file=sys.stderr)
        return 2
    return 0
