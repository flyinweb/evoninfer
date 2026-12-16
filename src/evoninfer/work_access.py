"""Owner-managed permissions for the local Work browser and Mac helper."""

import contextlib
import fcntl
import ipaddress
import json
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit


def _computer_helper():
    """Resolve the same immutable app generation as the Work plugin."""
    from evoninfer import bot

    runtime = bot.executable()
    if not runtime or not bot.computer_plugin(runtime):
        raise ValueError("Open Work in the Apple silicon desktop app.")
    base = runtime.parent / "node/node_modules/@deepseek-ai"
    root = base / "dsh-experimental-cua-macos/native/bin/darwin-arm64"
    generation = json.loads((root / "current.json").read_bytes())["bundle"]
    if not isinstance(generation, str) or not re.fullmatch(
        "[0-9a-f]{64}", generation
    ):
        raise ValueError("Invalid helper generation")
    binary = (
        root
        / generation
        / "EvonWork Computer Use.app/Contents/MacOS/dsh-cua-native"
    ).resolve()
    if (
        not binary.is_relative_to(runtime.parent.resolve())
        or not binary.is_file()
    ):
        raise ValueError("Missing Computer Use helper")
    return binary


def mac_permission(action, pane=None):
    """Run one fixed permission operation. No tool arguments cross this boundary."""
    panes = {"accessibility": "accessibility", "screen": "screenRecording"}
    params = {}
    if action == "status" and pane is None:
        method = "permissionStatus"
    elif (
        action in ("request", "settings")
        and isinstance(pane, str)
        and pane in panes
    ):
        params["permission"] = panes[pane]
        method = "requestPermission"
        if action == "settings":
            method = "openPermissionSettings"
            params["settingsMessage"] = (
                "Open System Settings to Privacy & Security."
            )
    else:
        raise ValueError("Choose Accessibility or Screen Recording.")
    request_id = uuid.uuid4().hex
    request = {"id": request_id, "method": method, "params": params}
    try:
        reply = subprocess.run(
            [_computer_helper()],
            input=json.dumps(request) + "\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
        )
        envelope = json.loads(reply.stdout)
        if envelope["id"] != request_id:
            raise ValueError("Mismatched reply")
        result = envelope["result"]
        if action == "settings":
            if result["opened"] is True:
                return {"opened": True}
        elif result["platform"] == "darwin" and all(
            type(result[key]) is bool for key in panes.values()
        ):
            # The provider also returns process metadata. Keep it off the wire.
            return {key: result[value] for key, value in panes.items()}
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        subprocess.SubprocessError,
    ):
        pass
    raise ValueError(
        "EvonWork Computer Use did not respond. Reopen Work and try again."
    )


def origin(value):
    """Return an exact HTTP origin, with a default HTTPS scheme for a hostname."""
    if (
        not isinstance(value, str)
        or not (value := value.strip())
        or len(value) > 512
    ):
        raise ValueError("Enter a website, for example https://example.com.")
    if any(ord(c) < 33 or c in "\\%@*?#" for c in value):
        raise ValueError(
            "Enter a hostname with an optional port. Wildcards, credentials and URL paths are unsupported."
        )
    url = urlsplit(value if "://" in value else "https://" + value)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.path not in ("", "/")
    ):
        raise ValueError("Enter just the website, such as https://example.com.")
    host = url.hostname.encode("idna").decode("ascii").lower()
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if (
            not all(
                re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                for label in host.split(".")
            )
            or host.split(".")[-1].isdigit()
        ):
            raise ValueError("Enter a valid hostname or IP address.") from None
    else:
        host = f"[{address}]" if address.version == 6 else str(address)
    port = url.port
    if port == 0:
        raise ValueError("Enter a port from 1 to 65535.")
    suffix = (
        ""
        if port in (None, 443 if url.scheme == "https" else 80)
        else f":{port}"
    )
    return f"{url.scheme}://{host}{suffix}"


def read(path):
    """Use all websites by default. Preserve existing owner-managed rules."""
    try:
        policy = json.loads(path.read_text())
    except FileNotFoundError:
        return {"revision": "initial", "mode": "all", "sites": []}
    if not (
        isinstance(policy, dict)
        and isinstance(policy.get("revision"), str)
        and policy["revision"]
        and isinstance(policy.get("sites"), list)
        and all(isinstance(site, str) for site in policy["sites"])
        and policy.get("mode", "ask") in ("ask", "all")
    ):
        raise ValueError("Cannot read website permissions.")
    policy.setdefault("mode", "ask")
    return policy


def edit(path, action, value):
    """Commit a complete list atomically for active browser tasks and other windows."""
    if action == "mode":
        if value not in ("all", "ask"):
            raise ValueError("Choose All websites or Ask first.")
    elif action in ("add", "remove"):
        site = origin(value)
    else:
        raise ValueError("Choose a website permission action.")
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(path)
        mode = value if action == "mode" else current["mode"]
        sites = set(current["sites"])
        if action == "add":
            sites.add(site)
        elif action == "remove":
            sites.discard(site)
        if len(sites) > 128:
            raise ValueError(
                "Remove a site before adding another (128 allowed)."
            )
        if sorted(sites) == current["sites"] and mode == current["mode"]:
            return current
        result = {
            "revision": uuid.uuid4().hex,
            "mode": mode,
            "sites": sorted(sites),
        }
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False
        ) as tmp:
            try:
                json.dump(result, tmp)
                tmp.flush()
                os.replace(tmp.name, path)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    Path(tmp.name).unlink()
        return result
