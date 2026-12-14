"""Qualify daily macOS builds with a real offline workspace, stream and agent tool call."""

import argparse
import json
import os
import plistlib
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from check_background_service import check as check_background
from check_desktop_runtime import check as check_workspace
from measure_release_site import mounted, serving, utc
from qualify_paged_model import qualify as qualify_paged
from release_qualification import (
    PROTOCOL,
    check_daily,
    kernel_id,
    prior_measurement,
    reference,
    sha256,
    version,
)
from site_evidence import PUBLIC, ROOT

from evoninfer import config, setup_runtime
from evoninfer.store import Store


def qualify(image, tag, target, draft, paged_library=None):
    """Read artifact identity from the sealed bundle and verify the packaged engine."""
    started = utc()
    measured = prior_measurement(PUBLIC, tag, datetime.fromisoformat(started))
    with (
        tempfile.TemporaryDirectory() as volume,
        tempfile.TemporaryDirectory() as work,
    ):
        home = Path(work)
        with mounted(image, Path(volume)) as engine:
            info = plistlib.loads(
                (engine.parents[1] / "Info.plist").read_bytes()
            )
            if "v" + info["CFBundleShortVersionString"] != tag:
                raise ValueError(
                    "The signed app version differs from the requested tag"
                )
            source = info["EvonSourceCommit"]
            worker = sha256(engine / "libexec/native/bin/nano")
            check_workspace(engine.parent)
            with serving(engine, target, draft, home) as connection:
                models = connection.request("/v1/models", timeout=10)["data"]
                result = setup_runtime.verify(
                    connection,
                    Store(home / "smoke.sqlite3"),
                    lambda: None,
                    lambda step, detail: print(step, flush=True),
                )
            background = None
            if version(tag) >= version("v0.3.0"):
                installed = home / "Installed" / "local-engine"
                shutil.copytree(engine, installed, symlinks=True)
                background = check_background(
                    [installed / "evoninfer"], home, target, draft
                )
            paged = None
            if paged_library:
                paged = qualify_paged(engine, paged_library)
                paged["reader_sha256"] = sha256(
                    engine / "libexec/llama/llama-server"
                )
    release = {
        "schema": 1,
        "protocol": PROTOCOL,
        "tag": tag,
        "source": source,
        "image": image.name,
        "bytes": image.stat().st_size,
        "sha256": sha256(image),
        "worker_sha256": worker,
        "kernel_source_sha256": kernel_id(ROOT, source),
        "started_at": started,
        "completed_at": utc(),
        "checks": {
            "offline_workspace": True,
            "model_listed": any(m["id"] == config.MODEL for m in models),
            "streamed_answer": result["text"],
            "tool_requests": result["tool_requests"],
            "tool_receipt_verified": result["agent"]
            == "Verified tool, status and receipt",
        },
        "performance_reference": reference(
            PUBLIC, measured, kernel_id(ROOT, measured["source"])
        ),
    }
    if background is not None:
        release["background_service"] = background
    if paged is not None:
        release["paged_model"] = paged
    check_daily(PUBLIC, release, root=ROOT)
    return release


def main():
    """Publish a local receipt only after every signed-image check succeeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "target", "draft"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--paged-library",
        type=Path,
        help="Snapshot root containing the pinned UD-IQ1_S shards",
    )
    args = parser.parse_args()
    version(args.tag)
    if args.tag == "v0.5.0" and not args.paged_library:
        parser.error(
            "--paged-library is required for the first disk-backed release"
        )
    output = args.output or PUBLIC / "releases" / (args.tag + ".json")
    release = qualify(
        args.image.resolve(strict=True),
        args.tag,
        args.target.resolve(strict=True),
        args.draft.resolve(strict=True),
        args.paged_library.resolve(strict=True) if args.paged_library else None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=output.parent, delete=False
    ) as receipt:
        json.dump(release, receipt, indent=2, allow_nan=False)
        receipt.write("\n")
    os.replace(receipt.name, output)
    print(
        f"Verified {release['tag']} against its signed disk image. Receipt: {output}"
    )


if __name__ == "__main__":
    main()
