"""Command-line entry points for the local inference server and Studio clients."""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from evoninfer import config, datasets, paged_model
from evoninfer.client import NoRedirect, endpoint
from evoninfer.store import Store


def _serve(server, before_close=None, *, owner_pipe=None):
    stopping = False

    def request_stop(_signal, _frame):
        # The bootloader and the desktop process group may both deliver TERM.
        # A signal can interrupt its own handler; this assignment takes no lock.
        nonlocal stopping
        stopping = True

    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, request_stop)
    if owner_pipe:
        _watch_owner(owner_pipe)
    server.timeout = 0.5
    try:
        while not stopping and not getattr(server, "stop_requested", False):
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
        server.menu_key = secrets.token_urlsafe(32)
        print(
            json.dumps({"launch_url": url, "menu_key": server.menu_key}),
            flush=True,
        )
    else:
        print("Open Studio at " + url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
    _serve(
        server,
        owner_pipe="EVONWORK_WINDOW_LIFELINE_FD" if args.desktop else None,
    )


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


def _watch_owner(variable):
    """Stop this managed child when its exclusive parent pipe reaches EOF."""
    descriptor = os.environ.pop(variable, None)
    if descriptor is None:
        return
    fd = int(descriptor)
    os.set_inheritable(fd, False)

    def watch():
        with os.fdopen(fd, "rb") as pipe:
            pipe.read(1)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch, daemon=True).start()


def _build_backend(args, profile):
    """Create a fresh tokenizer and guarded pool for a validated engine profile."""
    from evoninfer.engine.load import create
    from evoninfer.hardware import identity
    from evoninfer.memory import MIB, MemoryGuard, effective_limit, footprint

    host = identity()
    physical = host["ram_bytes"]
    total = effective_limit(profile["total_mib"], physical)
    if getattr(args, "gguf", None):
        from evoninfer.engine import gguf

        if not physical or physical - total < 4 << 30:
            raise ValueError(
                "Leave 4 GiB for macOS and apps. On a 16 GB Mac use a 12 GiB engine limit."
            )
        if args.qwen4_m2max_bundle or args.agent_profile != "default":
            raise ValueError(
                "Select Automatic for disk-backed Qwen4 inference."
            )
        variant = getattr(args, "gguf_variant", None) or paged_model.VARIANT
        model, _ = paged_model.files(args.gguf, variant)
        binary = config.paged_dir(config.build_dir()) / "llama-server"
        draft = None
        if getattr(args, "gguf_draft", None):
            if args.no_draft:
                raise ValueError("Choose either a GGUF draft or --no-draft.")
            (draft,) = paged_model.files(args.gguf_draft, paged_model.DRAFT)
        reader = paged_model.reader(
            host,
            total,
            variant,
            sparse=binary.with_name("evon-ple-v1").is_file(),
            cpu=getattr(args, "gguf_cpu", False),
            prompt_batch=getattr(args, "gguf_prompt_batch", None),
            recirculation=getattr(args, "gguf_recirculation", False),
            prefill=getattr(args, "gguf_prefill", None) or "auto",
            draft=draft,
        )
        limit = profile["metal_limit_mib"] * (1 << 20)
        if reader.metal and limit and limit < total:
            raise ValueError(
                "For Metal GGUF, lower the engine limit to the Metal limit or raise the Metal limit."
            )
        backend = gguf.GgufBackend(binary, model, profile, total, reader=reader)
        guard = MemoryGuard(backend, total, profile["idle_seconds"])
        guard.weight_bytes = model.stat().st_size + (
            draft.stat().st_size if draft else 0
        )
        backend.guard = guard
        backend.profile = dict(
            profile,
            dflash=bool(draft),
            agent_profile="default",
            verified_snapshots=getattr(args, "verified_snapshots", []),
            kernel=reader.kernel,
            disk_backed=True,
            engine_limit_bytes=total,
            prefix_requested=backend.prefix_requested,
            gguf_variant=variant,
            ple_cache_mib=reader.row_mib,
            prompt_microbatch=reader.microbatch,
            recirculation=bool(reader.feedback),
            compact_prefill=backend.compact,
            recurrent_checkpoints=reader.checkpoints,
            experimental_window=reader.prefill in paged_model.LONG_BATCHES,
            joined_tail=backend.join_tail,
            persistent_prefix=backend.store is not None,
        )
        return backend
    backend = create(
        profile["context"],
        profile["max_tokens"],
        profile["effort"],
        profile["slots"],
        not args.no_draft,
    )
    remaining = max(1, (total - (footprint(os.getpid()) or 0)) // MIB - 256)
    os.environ["EVONINFER_METAL_LIMIT_MIB"] = str(
        min(remaining, profile["metal_limit_mib"] or remaining)
    )
    weight_bytes = sum(
        p.stat().st_size
        for role in (("target",) if args.no_draft else ("target", "draft"))
        for p in config.model_path(role).glob("*.safetensors")
    )
    guard = MemoryGuard(backend, total, profile["idle_seconds"])
    guard.weight_bytes = weight_bytes
    backend.guard = guard
    backend.adaptive_draft = (
        not args.no_draft
        and args.agent_profile == "default"
        and not args.qwen4_m2max_bundle
        and getattr(args, "automatic_draft_policy", False)
    )
    backend.profile = dict(
        profile,
        adaptive_draft=backend.adaptive_draft,
        draft_missing=getattr(args, "draft_missing", False),
        engine_limit_bytes=total,
        dflash=not args.no_draft,
        agent_profile=args.agent_profile,
        verified_snapshots=getattr(args, "verified_snapshots", []),
        kernel="Qwen4 M2 Max Metal archive"
        if args.qwen4_m2max_bundle
        else "NanoAttention Metal · affine Q4",
    )
    return backend


def _select_local_profile(args, store):
    """Resolve bare serve and login-service launches without downloading files."""
    from evoninfer import hardware, model_files, setup_plan

    if args.gguf_prefill in paged_model.LONG_BATCHES:
        target_variant, minimum, reserve = paged_model.long_profile(
            args.gguf_prefill
        )
        if (
            args.context not in (None, paged_model.LONG_CONTEXT)
            or args.slots not in (None, 1)
            or args.gguf_variant not in (None, target_variant)
            or args.gguf_cpu
            or args.gguf_draft
            or args.gguf_prompt_batch
        ):
            raise ValueError(
                f"{args.gguf_prefill} needs one {target_variant} Metal slot, a 32,768-token window, "
                "automatic batching and no draft."
            )
        args.context = paged_model.LONG_CONTEXT
        args.slots = 1
        args.gguf_variant = target_variant

    if (
        args.gguf
        or args.qwen4_m2max_bundle
        or args.agent_profile != "default"
        or os.environ.get("NANO_TARGET_DIR")
        or os.environ.get("NANO_DRAFT_DIR")
    ):
        return
    host = hardware.identity()
    if host.get("arch") != "arm64" or not host.get("os", "").startswith(
        "macOS "
    ):
        return
    overrides = {
        k: getattr(args, k)
        for k in ("total_mib", "metal_limit_mib")
        if getattr(args, k, None) is not None
    }
    facts = setup_plan.overview(store, overrides=overrides)
    match = facts["hardware_profile"]
    if args.gguf_prefill in paged_model.LONG_BATCHES:
        # Automatic selection preserves Q4 on larger Macs. An explicit pilot
        # uses its pinned reader and must leave enough memory for macOS.
        budget = facts["budget_bytes"]
        if (
            not facts["paged_metal"]
            or not facts["sparse_rows"]
            or budget < minimum
            or host["ram_bytes"] - budget < reserve
        ):
            raise ValueError(
                f"{args.gguf_prefill} needs Metal with Splash PLE, at least "
                f"{minimum // paged_model.GIB} GiB for the engine and "
                f"{reserve // paged_model.GIB} GiB outside it."
            )
    elif not match:
        raise ValueError(
            "No safe local profile fits this Mac. Open Server > Model setup to review the runtime and memory limits."
        )
    saved = store.setting("engine_preferences", {}).get("profile", {})
    if args.slots is None:
        args.slots = saved.get("slots", 1)
    variant = args.gguf_variant or match["variant"]
    if (
        args.gguf_recirculation
        or args.gguf_cpu
        or args.gguf_prefill == "compact"
    ):
        variant = args.gguf_variant or paged_model.VARIANT
    if args.context is None and "context" not in saved:
        args.context = (
            min(match["context"], paged_model.MAX_CONTEXT)
            if variant in paged_model.MINIMUM
            else match["context"]
        )
    previous = (store.setting("setup_last_ready", {}) or {}).get("choice", {})
    library = (
        model_files.directory(previous.get("library", ""))
        if previous.get("variant") == variant
        else None
    )
    if variant in paged_model.MINIMUM:
        if variant not in facts["paged_variants"]:
            raise ValueError(
                "Install a compatible disk-backed reader in Server > Model setup."
            )
        args.gguf = model_files.verified_local_snapshot(store, variant, library)
        args.gguf_variant = variant
        args.verified_snapshots = [variant]
        return
    args.no_draft = args.no_draft or not match["draft"]
    target = model_files.verified_local_snapshot(store, variant, library)
    if not args.no_draft:
        try:
            draft = model_files.verified_local_snapshot(
                store, "DFlash2", library
            )
        except model_files.MissingSnapshot:
            # Upgrading an offline target-only install must not require a transfer.
            args.no_draft = True
            args.draft_missing = True
        else:
            os.environ["NANO_DRAFT_DIR"] = str(draft)
    os.environ["NANO_TARGET_DIR"] = str(target)
    args.verified_snapshots = (
        [variant] if args.no_draft else [variant, "DFlash2"]
    )


def _inference(args):
    from functools import partial

    from evoninfer import preferences, selfcheck
    from evoninfer.engine.host import EngineHost
    from evoninfer.instance import model_lease

    _watch_owner("EVONINFER_SETUP_LIFELINE_FD")
    store = Store()
    _select_local_profile(args, store)
    args.automatic_draft_policy = True
    if not args.gguf and (
        args.gguf_variant
        or args.gguf_cpu
        or args.gguf_draft
        or args.gguf_prompt_batch
        or args.gguf_recirculation
        or args.gguf_prefill
    ):
        raise ValueError("GGUF reader options require --gguf MODEL_DIRECTORY.")
    if getattr(args, "gguf", None):
        saved = preferences.read(store)["profile"]
        if args.slots is None:
            args.slots = 1
        if args.context is None:
            args.context = min(saved["context"], paged_model.MAX_CONTEXT)
        if args.max_tokens is None:
            args.max_tokens = min(saved["max_tokens"], args.context - 1)
        if args.total_mib is None:
            args.total_mib = saved["total_mib"]
    profile = preferences.launch(store, args)
    with model_lease(config.model_path("target")):
        if args.agent_profile == "throughput":
            os.environ.update(
                EVONINFER_SEMANTIC_PREFIX="1",
                EVONINFER_CONTINUATION_REPAIR="1",
                EVONINFER_REQUEST_PROPOSALS="1",
                NANO_DFLASH_FIRST_TOOL_EXACT="1",
            )
        if args.qwen4_m2max_bundle is not None:
            bundle = args.qwen4_m2max_bundle.expanduser().resolve()
            if not (bundle / "manifest.json").is_file():
                raise ValueError(
                    f"No compiled Qwen4 M2 Max profile at {bundle}"
                )
            os.environ["EVONINFER_QWEN4_M2MAX_BUNDLE"] = str(bundle)
        os.environ["EVONINFER_ENGINE_OWNER_PID"] = str(os.getpid())
        host = EngineHost(
            profile,
            config.api_key(),
            store,
            partial(_build_backend, args),
            qualify=selfcheck.qualify,
        )
        print(
            json.dumps(
                {
                    "state": "ready",
                    "base_url": host.url(host.server),
                    "report_id": host.server.backend.startup["report_id"],
                    "model": config.MODEL,
                }
            ),
            flush=True,
        )
        _serve(host)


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


def _fetch(workers):
    from evoninfer import model_files

    stopped = threading.Event()
    last = 0.0

    def check():
        if stopped.is_set():
            raise InterruptedError(
                "Download paused. Run models fetch again to resume."
            )

    def report(stage, filename, amount, total):
        nonlocal last
        now = time.monotonic()
        if now - last >= 1 or amount == total and stage == "Verified":
            print(
                f"{stage} {filename} · {amount / (1 << 20):,.1f}/{total / (1 << 20):,.1f} MiB",
                file=sys.stderr,
                flush=True,
            )
            last = now

    # Let worker threads checkpoint before the main thread exits on Ctrl-C.
    previous = signal.signal(signal.SIGINT, lambda *_: stopped.set())
    try:
        for role, name in (("target", "MLX Q4"), ("draft", "DFlash2")):
            destination = config.model_path(role)
            check()
            receipts = {}
            snapshot = model_files.inventory(
                name, receipts, install_dir=destination
            )
            if snapshot["remaining"] and os.environ.get(
                "HF_HUB_OFFLINE", ""
            ).upper() in ("1", "ON", "YES", "TRUE"):
                raise ValueError(
                    "Model bytes are missing while HF_HUB_OFFLINE is enabled"
                )
            model_files.prepare(
                snapshot,
                receipts,
                receipts.__setitem__,
                check,
                report,
                workers=workers,
            )
            print(f"Verified {role} at {snapshot['revision']} in {destination}")
    finally:
        signal.signal(signal.SIGINT, previous)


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
    parser.add_argument("--version", action="version", version="%(prog)s 0.6.0")
    cmds = parser.add_subparsers(dest="cmd", required=True)
    p = cmds.add_parser("console", help="Open EvonWork in a browser")
    p.add_argument("--port", type=int, default=config.STUDIO_PORT)
    p.add_argument("--api-url")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--allow-code-tests", action="store_true")
    p.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    p = cmds.add_parser(
        "open", help="Open a fresh login link for a running EvonWork client"
    )
    p.add_argument("--port", type=int, default=config.STUDIO_PORT)
    p = cmds.add_parser("serve", help="Start the native inference API")
    p.add_argument(
        "--background",
        action="store_true",
        help="Run the API as a macOS login service with crash recovery.",
    )
    p.add_argument(
        "--agent-profile",
        choices=("default", "throughput"),
        default="default",
        help="Enable measured cache checkpoints, target-verified proposals and bounded format repair.",
    )
    p.add_argument(
        "--qwen4-m2max-bundle",
        metavar="DIRECTORY",
        type=Path,
        help="Load a local Qwen4/DFlash2 Metal profile for the 38-core, 96 GiB M2 Max",
    )
    p.add_argument(
        "--no-draft",
        action="store_true",
        help="Run target-only Q4 decoding without allocating DFlash2",
    )
    p.add_argument("--port", type=int)
    p.add_argument("--context", type=int)
    p.add_argument(
        "--gguf",
        type=Path,
        metavar="MODEL_DIRECTORY",
        help="Load a verified disk-backed Qwen4 snapshot with one resident conversation.",
    )
    strategy = p.add_mutually_exclusive_group()
    strategy.add_argument(
        "--gguf-prefill",
        choices=("auto", "compact", "standard", *paged_model.LONG_BATCHES),
        help="Override GGUF prompt processing. Experimental 32K modes use one Metal slot. "
        "Choose branch-32k or cold-32k for IQ1_S, or iq2-32k (256) or iq2-cold-32k (2048) for IQ2_XXS.",
    )
    strategy.add_argument(
        "--gguf-recirculation",
        action="store_true",
        help="Experimental IQ1_S Metal feedback. Replays each token, slows prefill and disables disk prefix reuse.",
    )
    p.add_argument(
        "--gguf-prompt-batch",
        type=int,
        choices=(128, 256),
        help="Limit prompt microbatch size for Metal with Splash PLE",
    )
    p.add_argument("--gguf-variant", choices=tuple(paged_model.MINIMUM))
    p.add_argument("--gguf-draft", type=Path, metavar="DRAFT_DIRECTORY")
    p.add_argument(
        "--gguf-cpu",
        action="store_true",
        help="Keep IQ1_S on CPU for a Mac without Metal.",
    )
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
        help="Total engine memory budget in MiB, 0 for 75%% of RAM",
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
    policy = cmds.add_parser(
        "service", help="Manage the per-user macOS background server"
    )
    policy.add_argument(
        "action", choices=("start", "stop", "status", "disable", "run")
    )
    doctor = cmds.add_parser("doctor", help="Inspect local setup")
    checks = doctor.add_mutually_exclusive_group()
    checks.add_argument(
        "--report",
        action="store_true",
        help="Save and print a redacted local preflight report",
    )
    checks.add_argument(
        "--live",
        action="store_true",
        help="Test streaming and tool use on the local engine and save a report",
    )
    cmds.add_parser("selftest", help="Verify the bundled datasets offline")
    cmds.add_parser(
        "key", help="Print the local API credential for an authorized client"
    )
    model_commands = cmds.add_parser(
        "models", help="Manage Qwen4-35B-A3B weights"
    ).add_subparsers(dest="action", required=True)
    from evoninfer import model_transfer

    p = model_commands.add_parser(
        "fetch", help="Download or resume the pinned release target and draft"
    )
    p.add_argument(
        "--workers",
        type=int,
        choices=range(1, model_transfer.MAX_WORKERS + 1),
        default=model_transfer.DEFAULT_WORKERS,
        help="Maximum concurrent download connections (default: %(default)s)",
    )
    p = model_commands.add_parser(
        "precisions", help="Compare Qwen4 weight formats offline"
    )
    p.add_argument(
        "--ram-gib", type=int, help="Physical RAM in GiB (default: this host)"
    )
    p.add_argument(
        "--total-mib",
        type=int,
        default=0,
        help="Planning budget in MiB (default: 75%% of RAM)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Include exact byte counts and artifact revisions",
    )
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
        elif args.cmd == "service":
            from evoninfer.background import BackgroundService

            service = BackgroundService(Store())
            if args.action == "run":
                return service.run()
            if args.action == "start":
                result = service.start()
            elif args.action in ("stop", "disable"):
                from evoninfer.setup import stop_managed

                result = stop_managed(service, disable=args.action == "disable")
            else:
                result = service.status()
            print(json.dumps(result))
        elif args.cmd == "serve":
            if args.background:
                from evoninfer import setup_runtime
                from evoninfer.background import BackgroundService, launch_spec

                store = Store()
                info = setup_runtime.installation()
                if not (info["available"] or info.get("gguf_available")):
                    raise ValueError(
                        "Install the local engine before enabling a background service."
                    )
                argv = list(sys.argv[1:] if argv is None else argv)
                flags = [x for x in argv[1:] if x != "--background"]
                env = dict(os.environ, **info["env"])
                for role in ("target", "draft"):
                    name = "NANO_" + role.upper() + "_DIR"
                    if name in os.environ:
                        env[name] = str(config.model_path(role))
                if args.qwen4_m2max_bundle:
                    for i, flag in enumerate(flags):
                        if flag == "--qwen4-m2max-bundle":
                            flags[i + 1] = str(
                                args.qwen4_m2max_bundle.resolve()
                            )
                        elif flag.startswith("--qwen4-m2max-bundle="):
                            flags[i] = "--qwen4-m2max-bundle=" + str(
                                args.qwen4_m2max_bundle.resolve()
                            )
                service = BackgroundService(store)
                print(
                    json.dumps(
                        service.start(launch_spec(info, flags, env, store))
                    )
                )
            else:
                _inference(args)
        elif args.cmd == "doctor":
            if args.report or args.live:
                from evoninfer import selfcheck

                receipt = selfcheck.doctor(Store(), live=args.live)
                print(json.dumps(receipt, indent=2))
                if receipt["status"] == "fail":
                    raise SystemExit(1)
            else:
                _doctor()
        elif args.cmd == "selftest":
            _selftest()
        elif args.cmd == "key":
            print(config.api_key())
        elif args.cmd == "models":
            if args.action == "fetch":
                _fetch(args.workers)
            else:
                from evoninfer import precision

                report = precision.plan(args.ram_gib, args.total_mib)
                print(
                    json.dumps(report, indent=2)
                    if args.json
                    else precision.display(report)
                )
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
