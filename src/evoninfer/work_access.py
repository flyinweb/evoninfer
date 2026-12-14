"""Owner-managed permissions for the local Work browser."""

import contextlib
import fcntl
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit


def open_permissions(pane):
    """Open a fixed macOS privacy pane after a click. Only macOS can grant access."""
    pages = {"accessibility": "Accessibility", "screen": "ScreenCapture"}
    if sys.platform != "darwin" or pane not in pages:
        raise ValueError("Choose an available macOS privacy setting.")
    subprocess.run(
        [
            "/usr/bin/open",
            "x-apple.systempreferences:com.apple.preference.security?Privacy_"
            + pages[pane],
        ],
        timeout=10,
        check=True,
    )
    return {"opened": True}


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
    """Return an empty allowlist until the owner adds a website."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {"revision": "initial", "sites": []}


def edit(path, action, value):
    """Commit a complete list atomically for active browser tasks and other windows."""
    if action not in ("add", "remove"):
        raise ValueError("Choose Add or Remove.")
    site = origin(value)
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(path)
        sites = set(current["sites"])
        if action == "add":
            sites.add(site)
        else:
            sites.discard(site)
        if len(sites) > 128:
            raise ValueError(
                "Remove a site before adding another (128 allowed)."
            )
        if sorted(sites) == current["sites"]:
            return current
        result = {"revision": uuid.uuid4().hex, "sites": sorted(sites)}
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
