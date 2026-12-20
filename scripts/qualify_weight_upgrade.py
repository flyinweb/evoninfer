"""Qualify an IQ1 upgrade, a restart and a stock rollback from a sealed image."""

import argparse
import json
import os
import plistlib
import shlex
import tempfile
from pathlib import Path

from measure_release_site import mounted, serving, utc
from release_qualification import sha256

from evoninfer import hardware, paged_model, setup_runtime, weight_channels
from evoninfer.store import Store

MODEL = "iq1-research-v1"
LIMIT = 12 << 30


def run(engine, folder, home, release, long):
    """Require an exact streamed response and fresh receipt under the real guard."""
    flags = [
        "--gguf",
        str(folder),
        "--context",
        "32768" if long else "16384",
        "--max-tokens",
        "4096",
        "--slots",
        "1",
        "--total-mib",
        "12288",
        "--no-draft",
    ]
    if release:
        flags.extend(["--gguf-release", release])
    if long:
        flags.extend(["--gguf-prefill", "cold-32k"])
    home.mkdir()
    try:
        with serving(engine, folder, folder, home, flags) as conn:
            result = setup_runtime.verify(
                conn,
                Store(home / "check.db"),
                lambda: None,
                lambda stage, _: print(stage, flush=True),
            )
            status = conn.request("/nano/diagnostics", timeout=30)
            profile = status["engine_profile"]
            guard = status["memory_guard"]
            print(
                json.dumps(
                    {
                        "release": profile.get("weight_release"),
                        "variant": profile["gguf_variant"],
                        "context": profile["context"],
                        "kernel": profile["kernel"],
                        "rows_mib": profile["ple_cache_mib"],
                        "answer": result["text"] == "42",
                        "agent": result["agent"],
                        "requests": result["tool_requests"],
                        "blocked": guard["blocked"],
                        "peak": guard["peak_resident_bytes"],
                        "limit": guard["limit_bytes"],
                    }
                ),
                flush=True,
            )
            if not (
                profile.get("weight_release") == release
                and profile["gguf_variant"] == paged_model.VARIANT
                and profile["context"] == (32768 if long else 16384)
                and profile["ple_cache_mib"] > 0
                and result["text"] == "42"
                and result["agent"] == "Verified tool, status and receipt"
                and result["tool_requests"] == 2
                and not guard["blocked"]
                and 0
                < guard["peak_resident_bytes"]
                <= guard["limit_bytes"]
                == LIMIT
            ):
                raise ValueError(
                    "Model identity, response, receipt or memory check failed"
                )
            return dict(
                weights=release or "original",
                kernel=profile["kernel"],
                context=profile["context"],
                stream=result["text"],
                tool_requests=result["tool_requests"],
                agent=result["agent"],
                peak_resident_bytes=guard["peak_resident_bytes"],
                limit_bytes=guard["limit_bytes"],
            )
    except Exception:
        if (home / "service.log").exists():
            print((home / "service.log").read_text()[-1200:])
        raise


def qualify(image, installed, stock):
    """Keep a mock hardware report separate from the native signed engine launch."""
    item = weight_channels.entry(MODEL)
    with (
        tempfile.TemporaryDirectory() as tmp,
        tempfile.TemporaryDirectory() as volume,
        mounted(image, Path(volume)) as engine,
    ):
        root = Path(tmp)
        info = plistlib.loads((engine.parents[1] / "Info.plist").read_bytes())
        report = dict(
            tag="v" + info["CFBundleShortVersionString"],
            source=info["EvonSourceCommit"],
            image_sha256=sha256(image),
            host=hardware.identity(),
            simulated_ram_bytes=16 << 30,
            revision=item["revision"],
            files=item["files"],
            delta=item["delta"],
            scope="The mock overrides detected RAM only. Native runs use the packaged launcher. All runs use the actual 12 GiB engine guard. No physical 16 GB or throughput claim.",
        )
        mock = root / "mock"
        mock.mkdir()
        # No production override. A separate test process injects the RAM value
        # into the sealed Python modules from the read-only mount.
        script = mock / "start.py"
        script.write_text("""from evoninfer import hardware, launcher, setup_plan
from evoninfer.store import Store
identity = hardware.identity()
hardware.identity = lambda: identity | {"ram_bytes": 16 << 30}
plan = setup_plan.overview(Store())
if plan["recommended"] != "GGUF UD-IQ1_S" or plan["budget_bytes"] != 12 << 30:
    raise ValueError("Unexpected 16 GB recommendation")
if not any(item["id"] == "iq1-research-v1" and item["compatible"] for item in plan["weight_updates"]["weights"]):
    raise ValueError("No compatible signed catalog")
raise SystemExit(launcher.main())
""")
        wrapper = mock / "evoninfer"
        wrapper.write_text(
            "#!/bin/sh\nexport EVONINFER_BUILD="
            + shlex.quote(str(engine / "libexec"))
            + "\nexec "
            + shlex.join(
                [str(engine / "python/bin/python3.12"), "-I", "-B", str(script)]
            )
            + ' "$@"\n'
        )
        os.chmod(wrapper, 0o700)
        report["mock"] = run(mock, installed, root / "simulated", MODEL, False)
        report["native_restart"] = run(
            engine, installed, root / "actual", MODEL, True
        )
        report["rollback"] = run(engine, stock, root / "original", None, False)
        report["checked_at"] = utc()
        return report


def main():
    """Write a release record only if every stage passed."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("image", "installed", "stock", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    record = qualify(
        args.image.resolve(), args.installed.resolve(), args.stock.resolve()
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
