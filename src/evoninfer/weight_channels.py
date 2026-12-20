"""Signed, append-only IQ1 model releases. Catalogs never supply executable code."""

import base64
import functools
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from evoninfer import config
from evoninfer import frozen_pack as pack

BUILD = 21
READER = "iq1-ple-v1"
REPO = "flyinweb/evoninfer-weights"
MIRROR = "memorylake-ai/evoninfer-weights"
URL = f"https://raw.githubusercontent.com/{MIRROR}/main/catalog/v1.json"
LIMIT = 65536


def canonical(data):
    """Encode catalog fields deterministically for detached signatures."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def contract(item):
    """Return only the reviewed two-shard layout."""
    return tuple((f["bytes"], f["sha256"]) for f in item["files"])


def _validate(item):
    if set(item) != {
        "id",
        "revision",
        "reader",
        "minimum_build",
        "files",
        "delta",
    } or not (
        re.fullmatch(r"iq1-research-v[1-9][0-9]{0,5}", item["id"])
        and re.fullmatch("[a-f0-9]{40}", item["revision"])
        and re.fullmatch("[a-z0-9-]{1,40}", item["reader"])
        and type(item["minimum_build"]) is int
        and item["minimum_build"] > 0
        and [f["file"] for f in item["files"]] == [pack.FIRST, pack.SECOND]
        and all(
            set(f) == {"file", "bytes", "sha256"}
            and type(f["bytes"]) is int
            and 0 < f["bytes"] <= 32 << 30
            and re.fullmatch("[a-f0-9]{64}", f["sha256"])
            for f in item["files"]
        )
    ):
        raise ValueError("Invalid IQ1 release metadata.")
    if item["delta"] is not None and (
        contract(item) != (pack.EXPERT, pack.NGRAM)
        or item["delta"]
        != dict(file="iq1.evondelta", bytes=pack.DELTA[0], sha256=pack.DELTA[1])
    ):
        raise ValueError("Unsupported reconstruction contract.")


@functools.lru_cache(maxsize=8)
def verified(raw):
    """Use the system verifier and a public key sealed in the app."""
    if len(raw) > LIMIT:
        raise ValueError("The model index exceeds the size limit.")
    try:
        data = json.loads(raw)
        catalog = data["catalog"]
        with tempfile.TemporaryDirectory() as folder:
            sig = Path(folder) / "signature"
            sig.write_bytes(base64.b64decode(data["signature"], validate=True))
            subprocess.run(
                [
                    "/usr/bin/openssl",
                    "dgst",
                    "-sha256",
                    "-verify",
                    str(config.DATA / "weights-public.pem"),
                    "-signature",
                    str(sig),
                ],
                input=canonical(catalog),
                capture_output=True,
                check=True,
                timeout=5,
            )
        weights = catalog["weights"]
        if not (
            catalog["schema"] == 1
            and type(catalog["serial"]) is int
            and catalog["serial"] > 0
            and weights
            and len({w["id"] for w in weights}) == len(weights)
        ):
            raise ValueError
        for item in weights:
            _validate(item)
        return catalog
    except (
        TypeError,
        KeyError,
        ValueError,
        RecursionError,
        subprocess.SubprocessError,
    ) as exc:
        raise ValueError("Cannot verify the signed model index.") from exc


def _cache():
    return config.state_dir() / "weight-index-v1.json"


def _advance(old, new):
    if (
        new["serial"] < old["serial"]
        or (new["serial"] == old["serial"] and new != old)
        or new["weights"][: len(old["weights"])] != old["weights"]
    ):
        raise ValueError(
            "The model index is older or changes a published release."
        )
    return new


def current():
    """Read the last verified catalog or the bundled fallback."""
    bundled = verified((config.DATA / "weights-catalog.json").read_bytes())
    try:
        with _cache().open("rb") as stream:
            return _advance(bundled, verified(stream.read(LIMIT + 1)))
    except (OSError, ValueError):
        return bundled


def compatible(item):
    """Check the client build and sealed reader ABI."""
    return item["reader"] == READER and item["minimum_build"] <= BUILD


def entry(name):
    """Resolve an approved compatible release by identifier."""
    for item in current()["weights"]:
        if name == item["id"] and compatible(item):
            return item
    raise ValueError(
        "Choose an IQ1 release supported by this version of EvonWork."
    )


def display_name(release):
    """Keep presentation independent of pinned file paths and catalog IDs."""
    return "MemoryLake-Agent-IQ1" if release == "iq1-research-v1" else release


def overview(store):
    """Describe model updates without initiating network access."""
    status = dict(
        enabled=store.setting("weight_auto", False),
        checked=store.setting("weight_checked", 0),
        reader=READER,
    )
    try:
        catalog = current()
        return dict(
            status,
            serial=catalog["serial"],
            weights=[
                dict(w, name=display_name(w["id"]), compatible=compatible(w))
                for w in catalog["weights"]
            ],
        )
    except (OSError, ValueError):
        return dict(
            status,
            weights=[],
            error="Model index unavailable. Original weights remain available.",
        )


def update(store, request):
    """Manual or opt-in checks. Never download weights during an index check."""
    if not isinstance(request, dict):
        raise ValueError("Choose a model update action.")
    if set(request) == {"enabled"} and type(request["enabled"]) is bool:
        store.set("weight_auto", request["enabled"])
    elif request in ({"check": "manual"}, {"check": "automatic"}):
        if request["check"] == "automatic" and (
            not store.setting("weight_auto", False)
            or time.time() - store.setting("weight_checked", 0) < 86400
        ):
            return overview(store)
        import fcntl

        try:
            with urllib.request.urlopen(URL, timeout=10) as response:
                raw = response.read(LIMIT + 1)
            new = verified(raw)
            path = _cache()
            with (path.parent / ".weight-index.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                _advance(current(), new)
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, delete=False
                ) as temp:
                    temp.write(raw)
                    temp.flush()
                    os.fsync(temp.fileno())
                os.replace(temp.name, path)
            store.set("weight_checked", int(time.time()))
        except (OSError, ValueError) as exc:
            raise ValueError(
                "Model update check failed. The previous verified index is still in use."
            ) from exc
    else:
        raise ValueError("Choose a model update action.")
    return overview(store)
