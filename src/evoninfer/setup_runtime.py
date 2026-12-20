"""Discover the local Metal worker and verify a real streaming agent session."""

import hashlib
import importlib.util
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

from evoninfer import config, datasets, evaluation, hardware, paged_model
from evoninfer.client import Client


def _adaptive_identity(reader):
    """Bind the preview to the manifest. The worker verifies each file at launch."""
    from evoninfer.engine import metal_route

    marker = reader.with_name(metal_route.MARKER)
    try:
        if marker.is_symlink() or not marker.is_file():
            return None
        with marker.open("rb") as stream:
            raw = stream.read(4096)
        if len(raw) >= 4096:
            return None
        manifest = json.loads(raw)
        if (
            not isinstance(manifest, dict)
            or manifest.get("shader") != metal_route.SHADER
            or not isinstance(manifest.get("assets"), dict)
            or set(manifest["assets"]) != set(metal_route.ASSETS)
        ):
            return None
        return hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RecursionError):
        return None


def installation():
    """Locate the engine paired with this client, including a packaged Mac app."""
    frozen = getattr(sys, "frozen", False)
    project = (
        config.desktop_engine()
        if frozen
        else Path(__file__).resolve().parents[2]
    )
    build = project / "libexec" if frozen else config.build_dir()
    binary = build / "native/bin/nano"
    reader = config.paged_dir(build) / "llama-server"
    minimum = None
    if binary.is_file():
        with binary.open("rb") as src:
            header = src.read(32)
            if len(header) == 32 and struct.unpack_from("<II", header) == (
                0xFEEDFACF,
                0x0100000C,
            ):
                for _ in range(
                    min(4096, struct.unpack_from("<I", header, 16)[0])
                ):
                    command = src.read(8)
                    if len(command) != 8:
                        break
                    kind, size = struct.unpack("<II", command)
                    if not 8 <= size <= 1024 * 1024:
                        break
                    data = src.read(size - 8)
                    if kind in (0x32, 0x24) and len(data) >= 8:
                        value = struct.unpack_from(
                            "<I", data, 4 if kind == 0x32 else 0
                        )[0]
                        minimum = (
                            f"{value >> 16}.{value >> 8 & 255}.{value & 255}"
                        )
                        break
    env = {}
    dependencies = False
    if frozen:
        python = project / "python/bin/python3.12"
        command = (
            [str(python), "-I", "-B", "-m", "evoninfer"]
            if os.access(python, os.X_OK)
            else []
        )
    elif importlib.util.find_spec("transformers"):
        command = [sys.executable, "-m", "evoninfer"]
    else:
        uv = shutil.which("uv")
        if (
            not uv
            or not Path(uv).is_file()
            or not (project / "uv.lock").is_file()
        ):
            command = []
        else:
            dependencies = True
            command = [
                uv,
                "run",
                "--locked",
                "--no-dev",
                "--no-editable",
                "--extra",
                "inference",
                "--python",
                "3.12",
                "--project",
                str(project),
                "python",
                "-m",
                "evoninfer",
            ]
            env.update(
                UV_PROJECT_ENVIRONMENT=str(config.state_dir() / "engine-venv"),
                PYTHONPATH=str(project / "src"),
                PYTHONDONTWRITEBYTECODE="1",
            )
    env["EVONINFER_BUILD"] = str(build)
    available = bool(
        command
        and minimum
        and os.access(binary, os.X_OK)
        and (build / "fusion/release/libnano_inferd_core.dylib").is_file()
    )
    return dict(
        available=available,
        sparse_rows=reader.with_name("evon-ple-v1").is_file(),
        reader_features=paged_model.capabilities(reader),
        adaptive_mma=_adaptive_identity(reader),
        gguf_available=bool(
            command
            and os.access(reader, os.X_OK)
            and (build / "fusion/release/libnano_inferd_core.dylib").is_file()
        ),
        minimum=minimum,
        command=command,
        env=env,
        dependencies=dependencies,
    )


def kernel_profiles(reference):
    """List local archives matching the chip, OS build and pinned snapshots."""
    if not reference:
        return {}
    roots = [config.state_dir() / "kernels", config.build_dir() / "qwen4-m2max"]
    paths = [root / kind for root in roots for kind in ("embedded", "buffered")]
    if configured := os.environ.get("EVONINFER_QWEN4_M2MAX_BUNDLE"):
        paths.insert(0, Path(configured).expanduser())
    build = hardware.os_build()
    choices = {}
    for path in paths:
        try:
            data = json.loads((path / "manifest.json").read_text())
            kind = data.get("weights")
            if (
                kind not in ("embedded", "buffered")
                or kind in choices
                or data.get("format") != 1
                or data.get("profile") != "qwen4-35b-a3b-dflash2-m2max-38"
                or data.get("os_build") != build
                or data.get("target_revision")
                != config.MODEL_FILES["target"][1]
                or data.get("draft_revision") != config.MODEL_FILES["draft"][1]
            ):
                continue
            with (path / "pipelines.metallib").open("rb") as src:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
            if digest != data["archive_sha256"]:
                continue
            choices[kind] = dict(
                path=str(path.resolve()),
                digest=digest,
                pipelines=data["pipeline_count"],
                label=f"M2 Max compiled · {kind}",
            )
        except (OSError, KeyError, ValueError, AttributeError):
            continue
    return choices


def choose_folder():
    """Show a user-initiated macOS folder picker on the Studio host."""
    if sys.platform != "darwin":
        raise ValueError("Enter a folder path on the Studio host")
    try:
        picker = subprocess.run(
            [
                "/usr/bin/osascript",
                "-e",
                'POSIX path of (choose folder with prompt "Choose a folder for evoninfer")',
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(
            "Folder selection is unavailable. Enter the path in the field."
        ) from exc
    if picker.returncode:
        if "(-128)" in picker.stderr:
            return None
        raise ValueError("Enter the folder path on this Mac to continue")
    return picker.stdout.strip()


def occupied(port):
    """Check a local listener without sending its process any credentials."""
    with socket.socket() as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def verify(conn, store, check, report):
    """Require a complete content stream and a two-turn fresh tool receipt."""
    # A cold macOS hardware survey can start several bounded system probes.
    initial = conn.request("/nano/diagnostics", timeout=25)
    if initial.get("model") != config.MODEL:
        raise ValueError(
            "The connected engine did not identify the Qwen4-35B-A3B model"
        )
    uid = "setup-" + uuid.uuid4().hex
    started = time.monotonic()
    first = None
    content = []
    done = finished = False
    body = dict(
        model=config.MODEL,
        messages=[dict(role="user", content="Reply only with the digits 42.")],
        temperature=0,
        reasoning_effort="off",
        max_tokens=32,
        stream=True,
        user=uid,
    )
    report("Testing first response", "Waiting for committed text")
    with conn.open(
        "/v1/chat/completions", "POST", body, timeout=180
    ) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("The engine did not return an event stream")
        for raw in response:
            check()
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            for choice in json.loads(data).get("choices", []):
                fragment = choice.get("delta", {}).get("content")
                if fragment:
                    if first is None:
                        first = time.monotonic()
                    content.append(fragment)
                if choice.get("finish_reason") == "stop":
                    finished = True
    if not done or not finished or not "".join(content).strip():
        raise ValueError(
            "The first response did not produce a complete text stream"
        )
    if "".join(content).strip() != "42":
        raise ValueError(
            "The streamed answer did not match the expected digits 42"
        )
    report(
        "Testing agent tools", "Checking the tool arguments and fresh receipt"
    )
    check()
    case = datasets.get(store, "agent-tools")["cases"][0]
    client = Client(
        *conn.credentials(),
        uid + "-agent",
        effort="off",
        cancel=lambda: _cancelled(check),
    )
    grade = evaluation.grade_case(client, case)
    if not grade["passed"]:
        raise ValueError("Agent verification failed. " + grade["detail"])
    diagnostics = conn.request("/nano/diagnostics", timeout=25)
    if not initial.get("runtime_id") or diagnostics.get(
        "runtime_id"
    ) != initial.get("runtime_id"):
        raise ValueError(
            "The engine restarted during the setup check. Run verification again."
        )
    return dict(
        runtime_id=diagnostics.get("runtime_id"),
        text="".join(content)[:256],
        ttft_ms=round((first - started) * 1000),
        agent=grade["detail"],
        tool_requests=len(client.requests),
        peak_bytes=diagnostics.get("memory_guard", {}).get("peak_bytes"),
        worker_pid=diagnostics.get("worker_pid"),
        profile=diagnostics.get("engine_profile", {}),
        kernel=diagnostics.get("engine_profile", {}).get("kernel"),
        archive_hits=diagnostics.get("native", {}).get(
            "qwen4_m2max_archive_hits"
        ),
    )


def _cancelled(check):
    check()
    return False
