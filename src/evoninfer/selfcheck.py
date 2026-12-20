"""Redacted local readiness and end-to-end verification receipts."""

import json
import secrets
import tempfile
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from evoninfer import adaptive, config, preferences, setup_plan, setup_runtime

HISTORY = "setup_selfchecks"


def _save(store, report, runtime_id=None):
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT value FROM settings WHERE key=?", (HISTORY,)
        ).fetchone()
        history = json.loads(row[0]) if row else []
        if report["mode"] in ("serve", "verify", "startup"):
            ok = report["status"] != "fail" and bool(runtime_id)
            binding = (
                {"runtime": runtime_id, "report": report["id"]} if ok else {}
            )
            db.executemany(
                "INSERT OR REPLACE INTO settings VALUES (?,?)",
                [
                    ("adaptive_live_failure", json.dumps(not ok)),
                    ("setup_live_binding", json.dumps(binding)),
                ],
            )
        db.execute(
            "INSERT OR REPLACE INTO settings VALUES (?,?)",
            (HISTORY, json.dumps([report, *history[:9]])),
        )
    return report


def _check(name, status, message):
    return dict(name=name, status=status, message=message)


def record(store, plan, *, facts=None, job=None, phase=None):
    """Persist only allowlisted values, never a setup job, prompt or path."""
    facts = facts or setup_plan.overview(store)
    host = facts["host"]
    choice = plan["choice"]
    result = (job or {}).get("result") or {}
    checks = []
    mode = choice["intent"] if job else "preflight"
    live_only = mode in ("verify", "startup")
    failed = job and job["state"] == "failed"
    checks.append(
        _check(
            "Hardware",
            "pass" if host.get("ram_bytes") else "warning",
            "Memory detected."
            if host.get("ram_bytes")
            else "Could not determine physical memory.",
        )
    )
    pressure = facts["pressure"]
    checks.append(
        _check(
            "Memory pressure",
            {"Normal": "pass", "Critical": "fail"}.get(pressure, "warning"),
            pressure
            if pressure == "Normal"
            else f"{pressure}. Check Activity Monitor before starting.",
        )
    )
    if mode == "startup":
        admitted = bool(
            result and result.get("profile", {}).get("engine_limit_bytes")
        )
        checks.append(
            _check(
                "Runtime and memory limits",
                "pass" if admitted else "skipped",
                "The worker started with a configured engine limit."
                if admitted
                else "No active memory limit was reported.",
            )
        )
    elif mode in ("preflight", "serve"):
        blocks = plan["admission_blocks"]
        checks.append(
            _check(
                "Runtime and memory limits",
                "fail" if blocks else "pass",
                " ".join(blocks)
                if blocks
                else "The selected profile passes local admission.",
            )
        )
        if choice["context"] < config.CONTEXT:
            checks.append(
                _check(
                    "Work context",
                    "warning",
                    "Allow at least 16,384 tokens for agent tools.",
                )
            )
    else:
        checks.append(
            _check(
                "Runtime and memory limits",
                "skipped",
                "Run preflight for a specific configuration.",
            )
        )
    if not live_only:
        checks.append(
            _check(
                "Model storage",
                "pass" if plan["storage_ready"] else "fail",
                "The library has enough writable space."
                if plan["storage_ready"]
                else "Choose a writable volume with sufficient free space.",
            )
        )
    files = [f for pack in plan["snapshots"] for f in pack["files"]]
    verified = sum(f["verified"] for f in files)
    if (
        files
        and job
        and (
            not failed
            or phase
            in (
                "Starting engine",
                "Checking engine",
                "Testing first response",
                "Testing agent tools",
            )
        )
    ):
        verified = len(files)
    snapshots = plan.get("verified_snapshots", [])
    if mode == "startup" and snapshots:
        checks.append(
            _check(
                "Model integrity",
                "pass",
                "Pinned local snapshots verified against the model catalog.",
            )
        )
    elif not files:
        checks.append(
            _check(
                "Model integrity",
                "skipped",
                "The running engine check does not inspect files.",
            )
        )
    elif verified == len(files):
        checks.append(
            _check(
                "Model integrity",
                "pass",
                f"{verified} files matched verification receipts.",
            )
        )
    else:
        checks.append(
            _check(
                "Model integrity",
                "warning",
                f"{verified} of {len(files)} files verified. Prepare the model to download missing files and check their digests.",
            )
        )
    if mode == "preflight" and plan["listening"]:
        checks.append(
            _check(
                "API port",
                "warning",
                "Port in use. Test the running engine before starting another.",
            )
        )
    stream = agent = "skipped"
    if result:
        stream = agent = "pass"
    elif failed and phase == "Testing agent tools":
        stream, agent = "pass", "fail"
    elif failed and phase == "Testing first response":
        stream = "fail"
    checks.extend(
        [
            _check(
                "Streaming answer",
                stream,
                {
                    "pass": "Received 42 and the end of stream.",
                    "fail": "Check the model and streaming endpoint. Retry Test running engine.",
                    "skipped": "Run Test running engine for a real answer.",
                }[stream],
            ),
            _check(
                "Agent tools",
                agent,
                {
                    "pass": "Verified a fresh tool receipt on the same engine.",
                    "fail": "Check tool support, context and engine stability. Retry the full check.",
                    "skipped": "Requires a successful streaming check.",
                }[agent],
            ),
        ]
    )
    active = result.get("profile") or {}
    if active.get("prefix_requested") and not active.get("persistent_prefix"):
        checks.append(
            _check(
                "Disk prefix reuse",
                "warning",
                "The private cache could not open. Inference uses memory only. Check storage and folder permissions.",
            )
        )
    if active.get("draft_missing"):
        checks.append(
            _check(
                "DFlash2",
                "warning",
                "The draft is not installed. Using Q4 alone. Open Model setup to prepare DFlash2.",
            )
        )
    if active.get("recirculation"):
        checks.append(
            _check(
                "Recirculation",
                "warning",
                "Experimental feedback is active. This check does not establish a quality or speed improvement.",
            )
        )
    if failed:
        checks.append(
            _check(
                "Setup",
                "fail",
                "Check the local API and model identity."
                if phase == "Checking engine"
                else "Inspect setup progress on this Mac, correct the failure and retry.",
            )
        )
    status = next(
        (
            s
            for s in ("fail", "warning", "skipped")
            if any(c["status"] == s for c in checks)
        ),
        "pass",
    )
    report = dict(
        schema="evoninfer.selfcheck.v1",
        id=uuid.uuid4().hex,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        mode=mode,
        status="partial" if status == "skipped" else status,
        model=config.MODEL,
        client_build=adaptive.safe_build_id(),
        hardware={
            k: host.get(k)
            for k in (
                "chip",
                "arch",
                "os",
                "ram_bytes",
                "gpu_cores",
                "cpu_cores",
            )
        },
        checks=checks,
    )
    if failed and job.get("diagnostic"):
        report["startup_code"] = job["diagnostic"]["code"]
        report["incident"] = job["diagnostic"]["incident"]
    if mode == "startup" and snapshots:
        from evoninfer import model_files

        report["snapshots"] = [
            {"name": name, "revision": model_files.catalog()[name]["revision"]}
            for name in snapshots
        ]
    if mode in ("startup", "serve"):
        report["runtime_id"] = job.get("runtime_id") or result.get("runtime_id")
        skipped = [c["name"] for c in checks if c["status"] == "skipped"]
        report["decision"] = (
            "Startup blocked. Review the failed check before retrying."
            if status == "fail"
            else "Startup checks passed with warnings. Review the details below."
            if status == "warning"
            else "Streaming and tool calls passed."
            if skipped
            else "Startup checks passed. The engine qualified for local requests."
        )
        if skipped and status != "fail":
            report["decision"] += (
                " The following checks did not run — "
                + ", ".join(skipped)
                + "."
            )
    if not live_only:
        report["selection"] = {
            k: choice.get(k)
            for k in (
                "variant",
                "draft",
                "kernel",
                "context",
                "slots",
                "workload",
                "agent_profile",
                "prefix_first_tokens",
                "prompt_batch",
            )
        }
        if plan.get("scenarios"):
            report["selection"]["use_case"] = (
                plan.get("use_case") or "Custom settings"
            )
        report["snapshots"] = [
            {k: p[k] for k in ("name", "revision")} for p in plan["snapshots"]
        ]
        report["resources"] = dict(
            budget_bytes=plan["budget"],
            additional_disk_bytes=plan["disk_needed"],
            download_bytes=plan["download"],
            weight_bytes=plan["weights"],
        )
    if result:
        report["measurements"] = {
            k: result[k]
            for k in ("ttft_ms", "peak_bytes", "tool_requests")
            if type(result.get(k)) in (float, int)
        }
        report["active"] = {
            k: v
            for k, v in (result.get("profile") or {}).items()
            if k
            in (
                "context",
                "slots",
                "dflash",
                "adaptive_draft",
                "prefix_first_tokens",
                "prompt_microbatch",
                "ple_cache_mib",
                "recirculation",
                "engine_limit_bytes",
                "compact_prefill",
                "recurrent_checkpoints",
                "experimental_window",
                "joined_tail",
                "persistent_prefix",
                "max_tokens",
            )
            and type(v) in (bool, int)
        }
        if active.get("disk_backed") or active.get("dflash") is False:
            report["active"].pop("prefix_first_tokens", None)
        if mode in ("startup", "serve") and active:
            from evoninfer import paged_model
            from evoninfer.engine import providers

            provider = active.get("engine_provider")
            if isinstance(provider, str) and provider in providers.REGISTRY:
                report["active"]["engine_provider"] = provider
            variant = active.get("gguf_variant")
            # Export known names only. A custom endpoint can return arbitrary text.
            kernel = active.get("kernel")
            if variant in paged_model.MINIMUM:
                report["active"]["weights"] = variant
                for device in ("Metal", "CPU"):
                    if isinstance(kernel, str) and kernel.startswith(
                        f"llama.cpp b13104 · {variant} · {device} · "
                    ):
                        report["active"]["kernel"] = (
                            f"llama.cpp b13104 · {device}"
                        )
            elif kernel in (
                "NanoAttention Metal · affine Q4",
                "Qwen4 M2 Max Metal archive",
            ):
                report["active"].update(weights="MLX Q4", kernel=kernel)
    if not live_only:
        suggestion = plan["suggested"]
        report["recommendation"] = dict(
            variant=suggestion["recommended"],
            draft=suggestion["draft_recommended"],
            reason=suggestion["reason"],
        )
    return _save(store, report, result.get("runtime_id"))


def qualify(store, backend, runtime_id):
    """Test the actual worker on a private port before serving client traffic."""
    from evoninfer.api import create_server
    from evoninfer.connection import Connection
    from evoninfer.store import Store

    phase = "Checking engine"
    plan = {
        "choice": {"intent": "startup"},
        "snapshots": [],
        "verified_snapshots": getattr(backend, "profile", {}).get(
            "verified_snapshots", []
        ),
    }

    def progress(stage, _detail):
        nonlocal phase
        phase = stage

    job = dict(state="failed", runtime_id=runtime_id)
    try:
        # A fresh store keeps real API keys out and synthetic traces and
        # usage out of the operator's history. The model is never duplicated.
        with tempfile.TemporaryDirectory() as folder:
            isolated = Store(Path(folder) / "probe.db")
            key = secrets.token_urlsafe(32)
            with create_server(0, backend, key, isolated) as probe:
                probe.runtime_id = runtime_id
                thread = threading.Thread(
                    target=probe.serve_forever, args=(0.05,), daemon=True
                )
                thread.start()
                try:
                    conn = Connection(
                        f"http://127.0.0.1:{probe.server_port}/v1", key
                    )
                    result = setup_runtime.verify(
                        conn, isolated, lambda: None, progress
                    )
                    if result["runtime_id"] != runtime_id:
                        raise ValueError(
                            "The checked engine changed during startup."
                        )
                finally:
                    probe.shutdown()
                    thread.join()
        job.update(state="ready", result=result)
    finally:
        receipt = record(store, plan, job=job, phase=phase)
    if receipt["status"] == "fail":
        raise ValueError(
            "Startup self-check failed. Review the local report before starting."
        )
    backend.startup = dict(
        report_id=receipt["id"],
        text=result["text"],
        agent=result["agent"],
        runtime_id=runtime_id,
        ttft_ms=result["ttft_ms"],
        tool_requests=result["tool_requests"],
        peak_bytes=result.get("peak_bytes"),
        archive_hits=result.get("archive_hits"),
    )


def startup_result(conn, store):
    """Accept only this generation's local receipt during a managed launch."""
    info = conn.request("/nano/diagnostics", timeout=25)
    startup = info.get("startup") or {}
    binding = store.setting("setup_live_binding", {})
    if not (
        info.get("runtime_id")
        and startup.get("runtime_id") == info["runtime_id"]
        and startup.get("report_id")
        and binding
        == {"runtime": info["runtime_id"], "report": startup["report_id"]}
    ):
        return None
    return dict(
        startup,
        profile=info["engine_profile"],
        kernel=info["engine_profile"].get("kernel"),
        worker_pid=info.get("worker_pid"),
    )


def summary(store, job):
    """Expose only local receipts and the minimum setup progress metadata."""
    return dict(
        reports=store.setting(HISTORY, []),
        client_build=adaptive.safe_build_id(),
        saved=bool(store.setting("setup_last_ready", None)),
        tuning_blocked=store.setting("adaptive_live_failure", False),
        running=bool(job and job["state"] == "running"),
        progress=(job or {}).get("stage")
        if job and job["state"] == "running"
        else None,
    )


def saved_preflight(store, conn):
    """Use the last verified weights and the owner's current launch limits."""
    saved = store.setting("setup_last_ready", {}) or {}
    choice = dict(saved.get("choice", {}))
    if choice:
        profile = preferences.read(store)["profile"]
        choice.update(
            {k: profile[k] for k in ("context", "slots", "total_mib")}
        )
    return preflight(store, conn, choice)


def preflight(store, conn, choice):
    """Inspect a proposed local launch without starting or downloading anything."""
    facts = setup_plan.overview(store)
    if not isinstance(choice, dict):
        raise ValueError("Choose a setup configuration")
    try:
        plan = setup_plan.review(
            store, conn, dict(choice, intent="serve"), facts
        )
    except (OSError, ValueError):
        return _save(
            store,
            dict(
                schema="evoninfer.selfcheck.v1",
                id=uuid.uuid4().hex,
                created=datetime.now(UTC).isoformat(timespec="seconds"),
                mode="preflight",
                status="fail",
                model=config.MODEL,
                checks=[
                    _check(
                        "Setup configuration",
                        "fail",
                        "Review the selected package, memory limits and library folders on this Mac.",
                    ),
                    _check(
                        "Streaming answer",
                        "skipped",
                        "Resolve setup errors first.",
                    ),
                    _check(
                        "Agent tools", "skipped", "Resolve setup errors first."
                    ),
                ],
            ),
        )
    return record(store, plan, facts=facts)


def doctor(store, live=False):
    """Use the wizard checks at the local CLI, with inference explicitly opt-in."""
    from evoninfer.setup import local_connection

    conn = local_connection(store)
    if not live:
        return saved_preflight(store, conn)
    plan = setup_plan.review(store, conn, {"intent": "verify"})
    phase = "Checking engine"

    def progress(stage, _detail):
        nonlocal phase
        phase = stage

    try:
        result = setup_runtime.verify(conn, store, lambda: None, progress)
        job = dict(state="ready", result=result)
    except Exception:
        job = dict(state="failed")
    return record(store, plan, job=job, phase=phase)
