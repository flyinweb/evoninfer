"""Verify streaming, a graded tool call and resident memory for the 16 GB Mac profile."""

import argparse
import contextlib
import hashlib
import json
import secrets
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from measure_release_site import serving

from evoninfer import hardware, model_files, paged_model, setup_runtime
from evoninfer.store import Store


def qualify(engine, library):
    """Run the exact local engine with pinned files and the small Mac's memory cap."""
    catalog = model_files.catalog()[paged_model.VARIANT]
    for item in catalog["files"]:
        with (library / item["path"]).open("rb") as stream:
            if (
                "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
                != item["digest"]
            ):
                raise ValueError(
                    "The model files do not match the reviewed snapshot."
                )
    host = hardware.identity()
    model_identifier = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "hw.model"], text=True
    ).strip()
    hypervisor = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "kern.hv_vmm_present"],
        capture_output=True,
        text=True,
    )
    guest = hypervisor.stdout.strip() == "1" or model_identifier.startswith(
        "VirtualMac"
    )
    record = dict(
        measured_at=datetime.now(UTC).isoformat(),
        host=host,
        model_identifier=model_identifier,
        os_build=hardware.os_build(),
        virtual_mac=guest,
        physical_16gb=host["ram_bytes"] == 16 << 30
        and not guest
        and hypervisor.stdout.strip() == "0",
        model_revision=catalog["revision"],
        files=[
            {k: item[k] for k in ("path", "size", "digest")}
            for item in catalog["files"]
        ],
        variant=paged_model.VARIANT,
        reader=paged_model.reader(
            host,
            paged_model.MIN_BUDGET,
            paged_model.VARIANT,
            sparse=(engine / "libexec/llama/evon-ple-v1").is_file(),
        ).kernel,
        context=paged_model.MAX_CONTEXT,
        slots=1,
        budget_bytes=paged_model.MIN_BUDGET,
    )
    with tempfile.TemporaryDirectory(prefix="evon-paging-check-") as folder:
        home = Path(folder)
        with serving(
            engine,
            library,
            library,
            home,
            (
                "--gguf",
                str(library),
                "--context",
                str(paged_model.MAX_CONTEXT),
                "--max-tokens",
                "4096",
                "--slots",
                "1",
                "--total-mib",
                "12288",
                "--no-draft",
            ),
        ) as conn:
            fields = (
                "sampled_at",
                "pressure",
                "swap_used_bytes",
                "compressed_bytes",
                "wired_bytes",
            )
            before = conn.request("/nano/diagnostics", timeout=25)["hardware"]
            record["system_before"] = {
                key: before[key] for key in fields if key in before
            }
            try:
                record["result"] = setup_runtime.verify(
                    conn,
                    Store(home / "check.db"),
                    lambda: None,
                    lambda stage, _: print(stage, flush=True),
                )
            except (ValueError, ConnectionError, OSError) as error:
                record["error"] = str(error)
            with contextlib.suppress(ConnectionError, OSError):
                diagnostics = conn.request("/nano/diagnostics", timeout=25)
                record["memory"] = diagnostics["memory_guard"]
                after = diagnostics["hardware"]
                record["system_after"] = {
                    key: after[key] for key in fields if key in after
                }
            stats = record.get("memory", {})
            if (
                stats.get("blocked", True)
                or not 0
                < stats["peak_resident_bytes"]
                <= stats["limit_bytes"]
                == paged_model.MIN_BUDGET
            ):
                record["memory_error"] = (
                    "The combined API and worker resident memory check failed."
                )
            record["passed"] = (
                "result" in record
                and "memory_error" not in record
                and record["result"]["profile"]["kernel"] == record["reader"]
            )
    return record


def qualify_work(engine, library, chromium=None):
    """Grade the bundled Work conversation without loading the Q4 reference profile."""
    from capture_mac_release import check_small_window

    before = hardware.sample()
    with tempfile.TemporaryDirectory(prefix="evon-small-mac-work-") as temp:
        folder = Path(temp)
        workspace = folder / "Work"
        workspace.mkdir()
        receipt = "EV-" + secrets.token_hex(6).upper()
        (workspace / "release.txt").write_text(
            "Verification receipt: " + receipt
        )
        result = check_small_window(
            engine,
            folder / "state",
            library,
            library,
            workspace,
            receipt,
            paged_library=library,
            chromium=chromium,
            turn_timeout_s=1100,
        )
    calls = result["calls"]
    if (
        len(calls) < 3
        or not any(call.get("finish") == "tool_calls" for call in calls)
        or any(call.get("status") != 200 for call in calls)
    ):
        raise ValueError(
            "Work did not complete its greeting and graded file read."
        )
    stats = (
        "sampled_at",
        "ram_bytes",
        "pressure",
        "swap_used_bytes",
        "compressed_bytes",
    )
    for label, sample in (
        ("system_before", before),
        ("system_after", hardware.sample()),
    ):
        result[label] = {key: sample[key] for key in stats if key in sample}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        required=True,
        type=Path,
        help="Directory containing the evoninfer launcher",
    )
    parser.add_argument(
        "--library",
        required=True,
        type=Path,
        help="Snapshot root containing UD-IQ1_S",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--with-work",
        action="store_true",
        help="Also open normal Work, ask a question and verify a fresh file receipt",
    )
    parser.add_argument(
        "--chromium",
        type=Path,
        help="Use this Chromium executable for Work and setup checks (default: Playwright WebKit)",
    )
    parser.add_argument(
        "--setup-gallery",
        type=Path,
        help="On a 16 GB system, run the signed setup wizard and save its screenshots here",
    )
    args = parser.parse_args()
    if args.chromium and not (args.with_work or args.setup_gallery):
        parser.error("--chromium requires --with-work or --setup-gallery")
    if args.setup_gallery and hardware.identity()["ram_bytes"] != 16 << 30:
        parser.error(
            "--setup-gallery requires a Mac or macOS guest with 16 GiB total memory"
        )
    engine = args.engine.resolve()
    library = args.library.resolve()
    evidence = qualify(engine, library)
    if args.with_work and evidence["passed"]:
        from playwright.sync_api import Error

        try:
            evidence["work"] = qualify_work(engine, library, args.chromium)
        except (Error, OSError, ValueError, RuntimeError) as error:
            evidence["passed"] = False
            evidence["error"] = str(error)
    if args.setup_gallery:
        from check_small_mac_setup import check
        from playwright.sync_api import Error

        try:
            evidence["setup"], evidence["wizard"] = check(
                engine, library, args.setup_gallery, args.chromium
            )
        except (Error, OSError, ValueError, RuntimeError) as error:
            evidence["passed"] = False
            evidence["setup_error"] = str(error)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    if not evidence["passed"]:
        raise SystemExit(
            evidence.get("error")
            or evidence.get("setup_error")
            or evidence["memory_error"]
        )
