"""Exercise the signed setup wizard on a Mac with 16 GiB of installed memory."""

import secrets
import socket
import tempfile
import time
from pathlib import Path

from capture_mac_release import console
from playwright.sync_api import expect, sync_playwright

from evoninfer import hardware, paged_model
from evoninfer.connection import Connection
from evoninfer.store import Store


def check(engine, library, gallery, chromium=None):
    """Use the packaged UI to select, verify and start the recommended local engine."""
    if hardware.identity()["ram_bytes"] != 16 << 30:
        raise ValueError(
            "The setup check requires 16 GiB of total system memory"
        )
    gallery.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="evon-setup-check-") as directory:
        home = Path(directory)
        state = home / ".evoninfer"
        state.mkdir(mode=0o700)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}/v1"
        Store(state / "workspace.sqlite3").set("local_endpoint", url)
        connection = Connection(url, secrets.token_urlsafe(32))
        with (
            console(engine, home, connection) as ticket,
            sync_playwright() as pw,
        ):
            browser = (
                pw.chromium.launch(executable_path=str(chromium))
                if chromium
                else pw.webkit.launch()
            )
            page = browser.new_page(
                viewport={"width": 1440, "height": 950},
                locale="en-US",
                color_scheme="dark",
                reduced_motion="reduce",
            )
            try:
                setup, result = _use_wizard(page, ticket, library, gallery)
            finally:
                browser.close()
    return setup, {
        "host": setup["host"],
        "passed": True,
        "stage": "Engine ready",
        "used_recommended_profile": True,
        "model_download_bytes": 0,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "result": result,
    }


def _use_wizard(page, ticket, library, gallery):
    page.set_default_timeout(45_000)
    page.goto(ticket)
    skip = page.get_by_role("button", name="Skip", exact=True)
    if skip.is_visible():
        skip.click()
    page.get_by_role("button", name="Server", exact=True).click()
    page.locator('#sidebar [data-page="setup"]').click()
    expect(page.get_by_label("Setup action")).to_have_value("serve")
    expect(page.get_by_label("Weight package")).to_have_value(
        paged_model.VARIANT
    )
    status = page.locator(".setup-readiness")
    expect(status).to_contain_text(
        "16 GiB installed · 12 GiB engine limit · 4 GiB for macOS and apps"
    )
    # Read the same authenticated recommendation that supplies the visible form.
    overview = page.evaluate("async () => (await fetch('/api/setup')).json()")
    with page.expect_response(
        lambda response: (
            response.url.endswith("/api/setup/review")
            and response.request.post_data_json.get("source_folder")
            == str(library)
        )
    ) as reviewed:
        page.get_by_text(
            "Model storage and existing weights", exact=True
        ).click()
        source = page.get_by_label("Reuse weights from")
        source.fill(str(library))
        source.press("Tab")
    plan = reviewed.value.json()
    choice = plan["choice"]
    if plan["download"] or plan["blocks"] or not plan["paged"]:
        raise ValueError(
            "The wizard did not find the two local IQ1_S shards or could not start them"
        )
    installed = overview["host"]["ram_bytes"]
    setup = {
        "host": overview["host"],
        "recommended": overview["recommended"],
        "variant": choice["variant"],
        "engine_limit_bytes": plan["budget"],
        "available_to_system": installed - plan["budget"],
        "disk_weight_bytes": plan["weights"],
        "paged_reader": plan["paged"],
        "blocks": plan["blocks"],
        "context": choice["context"],
        "slots": choice["slots"],
    }
    metric = page.locator(".setup-summary .setup-stats > div").filter(
        has_text="Model download"
    )
    expect(metric.locator("strong")).to_have_text("0 B")
    expect(status).to_contain_text("Ready to prepare and test on this Mac")
    page.get_by_text("Model storage and existing weights", exact=True).click()
    status.scroll_into_view_if_needed()
    page.evaluate("document.fonts.ready")
    page.mouse.move(0, 0)
    page.screenshot(path=gallery / "setup-16gb.png", animations="disabled")
    page.get_by_role("button", name="Review configuration").click()
    trial = page.locator("#setup-trial")
    if trial.count():
        trial.check()
    page.get_by_role(
        "button", name="Use existing weights and start", exact=True
    ).click()
    deadline = time.monotonic() + 620
    while time.monotonic() < deadline:
        job = page.evaluate(
            "async () => (await (await fetch('/api/setup/job')).json()).job"
        )
        if job and job["state"] in {"ready", "failed", "paused"}:
            break
        time.sleep(1.5)
    else:
        raise TimeoutError(
            "The installed setup wizard did not finish verification"
        )
    if job["state"] != "ready":
        raise ValueError(f"{job['stage']} · {job['detail']}")
    expect(page.get_by_role("heading", name="Engine ready")).to_be_visible()
    expect(
        page.get_by_text("Verified tool, status and receipt", exact=True)
    ).to_be_visible()
    result = job["result"]
    if (
        result["text"] != "42"
        or result["tool_requests"] != 2
        or result["profile"]["kernel"] != plan["kernel"]
        or choice["variant"] != paged_model.VARIANT
        or result["profile"]["context"] != paged_model.MAX_CONTEXT
        or result["profile"]["slots"] != 1
    ):
        raise ValueError(
            "The wizard did not activate and verify the recommended disk-backed profile"
        )
    page.screenshot(
        path=gallery / "setup-16gb-ready.png", animations="disabled"
    )
    return setup, {
        key: result[key]
        for key in (
            "text",
            "agent",
            "tool_requests",
            "ttft_ms",
            "peak_bytes",
            "profile",
        )
    }
