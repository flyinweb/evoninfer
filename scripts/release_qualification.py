"""Bind daily installer usability to its own artifact and dated performance evidence."""

import hashlib
import json
import re
import subprocess
from datetime import datetime, timedelta, timezone

from desktop_download import digest as sha256

PROTOCOL = "mac-usability-v1"
SMALL_MAC_CAPTURES = {
    "setup_image_sha256": ("small_mac_setup_sha256", "setup-16gb.png"),
    "ready_image_sha256": ("small_mac_ready_sha256", "setup-16gb-ready.png"),
}
KERNEL_INPUTS = (
    "native/nanoattention/src",
    "native/nanoattention/include",
    "native/nanoattention/build.zig",
    "native/nanoattention/build.zig.zon",
    "native/fusion/src",
    "native/fusion/Cargo.toml",
    "native/fusion/Cargo.lock",
    "scripts/build_native.py",
    "scripts/compile_qwen4_m2max.py",
    "src/evoninfer/data/setup-files.json",
)
# Pre-reader tags have neither path. Once the overlay is present, bind both
# its native sources and the exact upstream revision and compiler options.
PAGED_INPUTS = ("native/evon-ple", "scripts/build_paged_reader.py")
TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)(?:-preview\.(\d+))?")


def version(tag):
    """Order releases numerically, with the final release after its previews."""
    match = TAG.fullmatch(tag)
    if not match:
        raise ValueError(f"Invalid Mac release tag {tag}")
    major, minor, patch, preview = match.groups()
    return (
        int(major),
        int(minor),
        int(patch),
        preview is None,
        int(preview or 0),
    )


def kernel_id(root, commit):
    """Hash tracked native build inputs and model locks, independent of packaging."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a full release commit")
    tree = subprocess.check_output(
        [
            "git",
            "ls-tree",
            "-r",
            "-z",
            commit,
            "--",
            *KERNEL_INPUTS,
            *PAGED_INPUTS,
        ],
        cwd=root,
    )
    entries = []
    for row in tree.rstrip(b"\0").split(b"\0"):
        if row:
            metadata, name = row.decode().split("\t", 1)
            entries.append((name, metadata))
    return kernel_hash(entries)


def kernel_hash(entries):
    """Produce the same identity from Git objects locally or via the public tree API."""
    selected = {}
    found = set()
    for name, metadata in entries:
        for path in KERNEL_INPUTS + PAGED_INPUTS:
            if name == path or name.startswith(path + "/"):
                selected[name] = metadata
                found.add(path)
                break
    required = set(KERNEL_INPUTS)
    if found.intersection(PAGED_INPUTS):
        required.update(PAGED_INPUTS)
    if missing := required - found:
        raise ValueError(
            "Missing native kernel inputs: " + ", ".join(sorted(missing))
        )
    digest = hashlib.sha256()
    for name, metadata in sorted(selected.items()):
        digest.update(f"{metadata}\t{name}\0".encode())
    return digest.hexdigest()


def ledger_files(tag):
    """Return the two independently measured workloads for a signed release."""
    version(tag)
    return {
        "case_ledger_sha256": f"benchmarks/{tag}.json",
        "recurrent_ledger_sha256": f"benchmarks/recurrent/{tag}.json",
    }


def receipt_files(release):
    """Identify immutable files the release publisher and verifier must agree on."""
    tag = release["tag"]
    if release.get("protocol") == PROTOCOL:
        files = ledger_files(release["performance_reference"]["tag"])
        files["qualification_sha256"] = f"releases/{tag}.json"
    else:
        files = ledger_files(tag)
    if version(tag) >= version("v0.2.0"):
        files["capture_sha256"] = f"assets/releases/{tag}/capture.json"
    if version(tag) >= version("v0.5.0"):
        files["edit_routing_sha256"] = (
            f"assets/releases/{tag}/edit-routing.json"
        )
    if tag == "v0.9.0":
        files["iq1_selection_sha256"] = f"assets/releases/{tag}/iq1.png"
        files["weight_upgrade_sha256"] = f"assets/releases/{tag}/weights.json"
        files["metal_smoke_sha256"] = f"assets/releases/{tag}/metal-smoke.json"
    if "paged_work_access_sha256" in release:
        files["paged_work_access_sha256"] = (
            f"assets/releases/{tag}/paged-work-access.json"
        )
    if "whole_machine_16gb" in release:
        folder = f"assets/releases/{tag}"
        files["small_mac_sha256"] = f"{folder}/macos-16gb.json"
        for field, (receipt, name) in SMALL_MAC_CAPTURES.items():
            if field in release["whole_machine_16gb"]:
                files[receipt] = f"{folder}/{name}"
    return files


def check_paged_work(work):
    """Require the ordinary greeting and file read to finish within the engine cap."""
    calls = work.get("calls", [])
    if not (
        work.get("context") == 16384
        and work.get("preset") == "Workspace essentials"
        and work.get("answered_greeting") is True
        and work.get("verified_workspace_file") is True
        and work.get("engine_limit_bytes") == 12 << 30
        and 0 < work.get("peak_resident_bytes", 0) <= 12 << 30
        and len(work.get("turn_seconds", [])) == 2
        and all(seconds > 0 for seconds in work["turn_seconds"])
        and len(calls) >= 3
        and any(call.get("finish") == "tool_calls" for call in calls)
        and all(call.get("status") == 200 for call in calls)
    ):
        raise ValueError(
            "The disk-backed Work session must answer and read its workspace file within the 12 GiB engine limit"
        )


def check_whole_machine(public, release):
    """Tie an optional 16 GB system claim to measured hardware, setup and Work."""
    entry = release["whole_machine_16gb"]
    files = receipt_files(release)
    path = public / files["small_mac_sha256"]
    if sha256(path) != entry.get("report_sha256"):
        raise ValueError("The 16 GB Mac qualification report changed")
    for field, (receipt, name) in SMALL_MAC_CAPTURES.items():
        if field in entry and sha256(public / files[receipt]) != entry[field]:
            raise ValueError(f"The 16 GB Mac capture {name} changed")
    report = json.loads(path.read_bytes())
    run = report["qualification"]
    host = run["host"]
    setup = report["setup"]
    guard = run["memory"]
    result = run["result"]
    if (
        report.get("tag") != release["tag"]
        or report.get("source") != release["source"]
        or report.get("image_sha256") != release["sha256"]
    ):
        raise ValueError(
            "The 16 GB Mac report belongs to a different installer"
        )
    system = entry.get("system")
    if (
        host.get("ram_bytes") != 16 << 30
        or setup.get("host") != host
        or system not in ("macOS guest", "physical Mac")
        or run.get("virtual_mac") is not (system == "macOS guest")
        or run.get("physical_16gb") is not (system == "physical Mac")
        or (
            system == "physical Mac"
            and run["model_identifier"].startswith("VirtualMac")
        )
    ):
        raise ValueError(
            "The 16 GB Mac hardware or virtualization label is incorrect"
        )
    if not (
        setup.get("variant")
        == setup.get("recommended")
        == run.get("variant")
        == "GGUF UD-IQ1_S"
        and setup.get("engine_limit_bytes")
        == run.get("budget_bytes")
        == guard.get("limit_bytes")
        == 12 << 30
        and setup.get("available_to_system") == 4 << 30
        and setup.get("disk_weight_bytes")
        == sum(item["size"] for item in run["files"])
        and setup["disk_weight_bytes"] > host["ram_bytes"]
        and setup.get("context") == run.get("context") == 16384
        and setup.get("slots") == run.get("slots") == 1
        and setup.get("paged_reader") is True
        and setup.get("blocks") == []
    ):
        raise ValueError(
            "The 16 GB Mac setup must select a usable 12 GiB, single-conversation profile"
        )
    wizard = report["wizard"]
    if not (
        wizard.get("passed") is True
        and wizard.get("host") == host
        and wizard.get("stage") == "Engine ready"
        and wizard.get("used_recommended_profile") is True
        and wizard.get("result", {}).get("text") == "42"
        and wizard["result"].get("tool_requests") == 2
        and wizard["result"].get("agent") == "Verified tool, status and receipt"
        and wizard["result"].get("profile", {}).get("kernel")
        == run.get("reader")
    ):
        raise ValueError(
            "The signed 16 GB setup wizard did not verify its recommended engine"
        )
    reference = release["paged_model"]
    if not (
        run.get("model_revision") == reference["model_revision"]
        and run.get("files") == reference["files"]
        and run.get("passed") is True
        and guard.get("blocked") is False
        and 0 < guard.get("peak_resident_bytes", 0) <= 12 << 30
        and result.get("text") == "42"
        and result.get("tool_requests") == 2
        and result.get("agent") == "Verified tool, status and receipt"
    ):
        raise ValueError(
            "The 16 GB Mac did not verify the pinned model, memory limit and agent result"
        )
    check_paged_work(run.get("work", {}))


def prior_measurement(public, tag, available_at):
    """Choose the newest earlier installer with both workloads finished by qualification."""
    candidates = sorted(
        (public / "benchmarks").glob("v*.json"),
        key=lambda path: version(path.stem),
        reverse=True,
    )
    for path in candidates:
        recurrent = path.parent / "recurrent" / path.name
        if version(path.stem) >= version(tag) or not recurrent.is_file():
            continue
        measured = json.loads(path.read_bytes())
        repeat = json.loads(recurrent.read_bytes())
        if all(
            datetime.fromisoformat(item["completed_at"]) <= available_at
            for item in (measured, repeat)
        ):
            return measured
    raise ValueError("No prior signed installer has both measured workloads")


def reference(public, measured, fingerprint):
    """Pin both original ledgers and the native source used by that installer."""
    return {
        "tag": measured["tag"],
        "source": measured["source"],
        "kernel_source_sha256": fingerprint,
        **{
            key: sha256(public / name)
            for key, name in ledger_files(measured["tag"]).items()
        },
    }


def check_daily(public, release, *, root=None):
    """Verify the usability receipt and original measurements before displaying them."""
    tag = release["tag"]
    if "whole_machine_16gb" in release:
        check_whole_machine(public, release)
    if "paged_work_access_sha256" in release:
        path = public / receipt_files(release)["paged_work_access_sha256"]
        record = json.loads(path.read_bytes())
        if (
            sha256(path) != release["paged_work_access_sha256"]
            or record["source"] != release["source"]
            or record["image_sha256"] != release["sha256"]
            or not any(
                run["passed"] is True
                and run["browser"]["result"]["form_submissions"] == 1
                and run["browser"]["result"]["receipt_verified"] is True
                and run["computer"]["result"] == "getCapabilities"
                and 0
                < run["engine_memory"]["peak_resident_bytes"]
                <= record["engine_limit_bytes"]
                == 12 << 30
                for run in record["runs"]
            )
        ):
            raise ValueError(
                "Invalid signed, disk-backed Work permissions record"
            )
    if version(tag) >= version("v0.5.0") or "paged_model" in release:
        paged = release.get("paged_model", {})
        guard = paged.get("memory", {})
        answered = paged.get("result", {})
        installed = paged.get("host", {}).get("ram_bytes")
        guest = paged.get("virtual_mac")
        physical_16gb = paged.get("physical_16gb")
        if (
            type(installed) is not int
            or installed < 16 << 30
            or type(guest) is not bool
            or type(physical_16gb) is not bool
            or (physical_16gb and (installed != 16 << 30 or guest))
            or (
                paged.get("model_identifier", "").startswith("VirtualMac")
                and not guest
            )
        ):
            raise ValueError(
                "Record the installed memory and distinguish a physical 16 GB Mac from a capped host or guest"
            )
        if not (
            paged.get("passed") is True
            and paged.get("budget_bytes") == 12 << 30
            and guard.get("blocked") is False
            and 0 < guard.get("peak_resident_bytes", 0) <= paged["budget_bytes"]
            and answered.get("text") == "42"
            and answered.get("tool_requests") == 2
            and answered.get("agent") == "Verified tool, status and receipt"
            and paged.get("variant") == "GGUF UD-IQ1_S"
            and re.fullmatch(r"[0-9a-f]{64}", paged.get("reader_sha256", ""))
        ):
            raise ValueError(
                "Missing signed disk-backed model, resident memory or agent qualification"
            )
    if version(release["tag"]) >= version("v0.3.0"):
        service = release.get("background_service", {})
        if not (
            service.get("launcher_exit_answer")
            == service.get("recovered_answer")
            == "42"
            and service.get("managed_pid_changed") is True
            and service.get("manual_stop_survived_throttle") is True
            and service.get("agent_profile") == "throughput"
            and all(
                re.fullmatch(r"[0-9a-f]{32}", service.get(k, ""))
                for k in ("runtime_before", "runtime_after")
            )
            and service["runtime_before"] != service["runtime_after"]
        ):
            raise ValueError(
                "Missing signed background service and crash recovery qualification"
            )
    ref = release["performance_reference"]
    if (
        release["schema"] != 1
        or release["protocol"] != PROTOCOL
        or version(ref["tag"]) >= version(tag)
        or release["image"] != f"EvonWork-{tag[1:]}-arm64.dmg"
        or type(release["bytes"]) is not int
        or release["bytes"] < 1
        or not re.fullmatch(r"[0-9a-f]{40}", release["source"])
    ):
        raise ValueError(
            "Invalid daily release identity or measurement reference"
        )
    for value in (
        release["sha256"],
        release["kernel_source_sha256"],
        release["worker_sha256"],
        ref["kernel_source_sha256"],
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Invalid qualification digest")
    start, end = (
        datetime.fromisoformat(release[key])
        for key in ("started_at", "completed_at")
    )
    if (
        start.tzinfo is None
        or end.tzinfo is None
        or not start < end <= datetime.now(timezone.utc) + timedelta(minutes=5)
    ):
        raise ValueError("Invalid usability check timestamps")
    checks = release["checks"]
    if (
        checks.get("offline_workspace") is not True
        or checks.get("model_listed") is not True
        or checks.get("streamed_answer") != "42"
        or checks.get("tool_receipt_verified") is not True
        or checks.get("tool_requests") != 2
    ):
        raise ValueError(
            "Missing successful launch, model discovery, stream or tool round trip"
        )
    measured = prior_measurement(public, tag, start)
    if (
        measured["protocol"] != "ci-four-client-v1"
        or measured["tag"] != ref["tag"]
        or ref != reference(public, measured, ref["kernel_source_sha256"])
    ):
        raise ValueError(
            "Performance reference differs from the measured installer ledgers"
        )
    if root and (
        kernel_id(root, release["source"]) != release["kernel_source_sha256"]
        or kernel_id(root, ref["source"]) != ref["kernel_source_sha256"]
    ):
        raise ValueError(
            "Kernel identity differs from the signed release source"
        )
