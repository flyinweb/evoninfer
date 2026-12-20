"""Capture the signed Work and Server interfaces and exercise their live controls."""

import argparse
import hashlib
import json
import os
import plistlib
import re
import secrets
import socket
import struct
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from check_work_automation import (
    browser_dialog,
    check_native_denial,
    check_revocation,
    native_dialog,
    native_panel,
    native_permissions,
)
from console_layout import (
    REPORTED_SETUP_WIDTH,
    check_settings,
    check_setup,
    check_unchecked_setup,
    settings_surface,
    setup_geometry,
)
from measure_release_site import mounted, serving, utc
from playwright.sync_api import expect, sync_playwright
from release_qualification import sha256, version
from release_surfaces import layout_roles
from verify_bot import check_conversation

from evoninfer import keys, paged_model, preferences
from evoninfer.connection import Connection
from evoninfer.store import Store


@contextmanager
def console(engine, home, connection):
    """Launch the sealed app's console sidecar with a disposable local workspace."""
    url, key = connection.credentials()
    env = dict(
        os.environ,
        HOME=str(home),
        EVONINFER_HOME=str(home / ".evoninfer"),
        EVONINFER_API_KEY=key,
        HF_HUB_OFFLINE="1",
    )
    with (home / "console.log").open("w") as log:
        proc = subprocess.Popen(
            [
                engine.parent / "evoninfer-client-host",
                "console",
                "--port",
                "0",
                "--api-url",
                url,
                "--desktop",
            ],
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            env=env,
        )
        try:
            yield json.loads(proc.stdout.readline())["launch_url"]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def wait_for_idle(connection, timeout=90):
    """Let trailing Work requests drain before testing a planned restart."""
    deadline = time.monotonic() + timeout
    idle_since = None
    while time.monotonic() < deadline:
        usage = connection.request("/nano/usage/1")
        if usage["generating"] or usage["queued"]:
            if idle_since is None:
                print(
                    "Waiting for active Work requests before restart.",
                    flush=True,
                )
            idle_since = None
        elif idle_since is None:
            idle_since = time.monotonic()
        elif time.monotonic() - idle_since >= 2:
            return
        time.sleep(0.5)
    raise ValueError("Work requests did not drain before restart")


def activate(button):
    """Verify the physical hit target and use the button's native keyboard action."""
    button.wait_for(state="visible")
    expect(button).to_be_enabled(timeout=45_000)
    button.scroll_into_view_if_needed()
    hit = button.evaluate("""element => {
        const box = element.getBoundingClientRect();
        const atCenter = element.ownerDocument.elementFromPoint(
            box.left + box.width / 2, box.top + box.height / 2
        );
        return element.contains(atCenter);
    }""")
    if not hit:
        raise ValueError(f"Another element covers the center of {button}")
    button.press("Enter")


def open_workspace(page, ticket):
    """Open the bundled Work interface through its normal first-run controls."""
    page.set_default_timeout(45000)
    page.goto(ticket)
    agent = page.frame_locator("#bot-client").frame_locator("iframe")
    return agent


def check_selfcheck_export(page, home, store, connection):
    """Exercise the installed report view, then compare its export to local history."""
    activate(page.locator('#sidebar [data-page="reports"]'))
    previous = {row["id"] for row in store.setting("setup_selfchecks", [])}
    activate(page.get_by_role("button", name="Run live check"))
    panel = page.locator(".report-main")
    # Startup can already say "Live tests passed" on this engine. Wait for
    # the manual report before comparing its export with the newest receipt.
    expect(panel.locator(".report-label")).to_contain_text(
        "Live check ·", timeout=120_000
    )
    expect(panel).to_contain_text("Live tests passed", timeout=120_000)
    expect(panel).to_contain_text(
        "Verified on the current engine instance", timeout=15_000
    )
    with page.expect_download() as pending:
        page.get_by_role("button", name="Export JSON").click()
    path = home / "self-check.json"
    pending.value.save_as(path)
    raw = path.read_text()
    report = json.loads(raw)
    if report["mode"] != "verify" or report["id"] in previous:
        raise ValueError(
            "Expected a new manual live check after engine startup"
        )
    if report != store.setting("setup_selfchecks")[0] or any(
        value in raw
        for value in (
            connection.credentials()[1],
            str(home),
            str(Path.home()),
            "runtime_id",
        )
    ):
        raise ValueError(
            "The self-check export differed from history or exposed a local identifier"
        )
    return {
        "schema": report["schema"],
        "mode": report["mode"],
        "status": report["status"],
        "checks": {item["name"]: item["status"] for item in report["checks"]},
        "tool_requests": report["measurements"]["tool_requests"],
        "export_matches_history": True,
    }


def check_small_window(
    engine,
    home,
    target,
    draft,
    folder,
    receipt,
    *,
    automation=None,
    ordinary=True,
    all_websites=False,
    paged_library=None,
    chromium=None,
    turn_timeout_s=None,
):
    """Exercise ordinary Work with the 8K Metal or disk-backed local model."""
    home.mkdir()
    state = home / ".evoninfer"
    state.mkdir(mode=0o700)
    private = state / "work/workspace"
    private.mkdir(mode=0o700, parents=True)
    (private / "release.txt").write_bytes((folder / "release.txt").read_bytes())
    context = paged_model.MAX_CONTEXT if paged_library else 8192
    options = (
        "--context",
        str(context),
        "--max-tokens",
        "4096",
        "--slots",
        "1" if paged_library else "4",
        "--no-draft",
    )
    if paged_library:
        options += ("--gguf", str(paged_library), "--total-mib", "12288")
    with (
        serving(engine, target, draft, home, options) as connection,
        console(engine, home, connection) as ticket,
        sync_playwright() as pw,
    ):
        profile = connection.request("/nano/diagnostics")["engine_profile"]
        if (profile["context"], profile["max_tokens"], profile["dflash"]) != (
            context,
            4096,
            False,
        ):
            raise ValueError(
                "The signed engine did not start in the requested target-only profile"
            )
        connection.request("/nano/tracing", "PUT", {"enabled": True})
        browser = (
            pw.chromium.launch(executable_path=str(chromium))
            if chromium
            else pw.webkit.launch()
        )
        page = browser.new_page(locale="en-US")
        agent = open_workspace(page, ticket)
        expect(
            agent.get_by_title("Choose the agent preset for your new task")
        ).to_have_text("Workspace essentials")
        turns, _ = check_conversation(
            agent,
            agent.locator("[contenteditable=true]").first,
            "small-window",
            receipt,
            turn_timeout_s=turn_timeout_s or (600 if paged_library else 180),
        )
        calls = [
            {
                key: row[key]
                for key in (
                    "status",
                    "input_tokens",
                    "output_tokens",
                    "finish",
                    "tool_count",
                    "error",
                )
                if key in row
            }
            for row in reversed(connection.request("/nano/traces")["items"])
            if row["route"] == "/v1/chat/completions"
        ]
        features = {}
        if paged_library:
            diagnostics = connection.request("/nano/diagnostics")
            memory = diagnostics["memory_guard"]
            if (
                memory["blocked"]
                or memory["limit_bytes"] != paged_model.MIN_BUDGET
                or not 0
                < memory["peak_resident_bytes"]
                <= memory["limit_bytes"]
                or profile.get("gguf_variant") != paged_model.VARIANT
                or not profile.get("disk_backed")
            ):
                raise ValueError(
                    "The signed Work session exceeded its disk-backed profile."
                )
            features.update(
                peak_resident_bytes=memory["peak_resident_bytes"],
                engine_limit_bytes=memory["limit_bytes"],
                turn_seconds=[turn["visible_after_s"] for turn in turns],
                kernel=profile["kernel"],
                work_renderer=browser.browser_type.name,
                renderer_version=browser.version,
                browser_reports_online=agent.locator("body").evaluate(
                    "() => navigator.onLine"
                ),
            )
        if automation is not None:
            agent.get_by_text("New Session", exact=True).first.click()
            page.set_viewport_size({"width": 1440, "height": 950})
            harness = engine.parent / "harness"
            subprocess.run(
                [
                    harness / "bin/node",
                    Path(__file__).with_name("check_work_browser.mjs"),
                    harness,
                    *([] if ordinary else ["--legacy"]),
                    *([] if all_websites else ["--ask-only"]),
                ],
                check=True,
                timeout=120,
            )
            features["work_browser"] = browser_dialog(
                agent, ordinary=ordinary, page=page if all_websites else None
            )
            page.screenshot(
                path=automation / "browser.png", animations="disabled"
            )
            if ordinary:
                features["work_browser"].update(
                    check_revocation(page, agent, home, harness)
                )
                print(
                    "Saved site, revocation and denied visit verified.",
                    flush=True,
                )
            native_method = (
                native_dialog(agent, home, harness) if ordinary else None
            )
            if ordinary:
                refusal = check_native_denial(agent, home, harness)
                print(
                    "Computer use refused access:",
                    refusal["reason"],
                    flush=True,
                )
            native_panel(agent, ordinary=ordinary)
            page.screenshot(
                path=automation / "computer-use.png", animations="disabled"
            )
            features["computer_use"] = native_permissions(
                engine.parent / "harness"
            )
            features["computer_use"]["components_running"] = 3
            if ordinary:
                features["computer_use"]["work_method"] = native_method
                features["computer_use"]["denial"] = refusal
        browser.close()
        return {
            **features,
            "context": profile["context"],
            "maximum_output": profile["max_tokens"],
            "dflash": profile["dflash"],
            "preset": "Workspace essentials",
            "answered_greeting": True,
            "verified_workspace_file": True,
            "calls": calls,
        }


def capture_first_setup(engine, home, output):
    """Capture signed first-run recommendations before a server owns the port."""
    home.mkdir()
    port = 18767
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    conn = Connection(f"http://127.0.0.1:{port}/v1", secrets.token_urlsafe(32))
    with console(engine, home, conn) as ticket, sync_playwright() as pw:
        browser = pw.webkit.launch()
        page = browser.new_page(
            viewport={"width": 1280, "height": 850},
            locale="en-US",
            color_scheme="dark",
            reduced_motion="reduce",
        )
        page.goto(ticket)
        page.get_by_role("button", name="Server", exact=True).first.click()
        page.locator('#sidebar [data-page="setup"]').click()
        page.get_by_label("Setup action").select_option("serve")
        page.get_by_label("Weight package").select_option("MLX Q4")
        scenes = page.locator(".setup-scenes")
        repo = scenes.get_by_role("button", name="Read a codebase")
        repo.click()
        expect(repo).to_have_attribute("aria-pressed", "true")
        expect(scenes).to_contain_text("32,768 tokens")
        expect(scenes.locator(".scene-result")).to_be_visible(timeout=15_000)
        expect(page.locator(".setup-readiness")).to_contain_text(
            "Ready to prepare and test on this Mac"
        )
        draft = page.get_by_role(
            "checkbox", name="Include DFlash2 draft weights"
        )
        expect(draft).to_be_enabled()
        expect(draft).not_to_be_checked()
        expect(
            page.get_by_role("button", name="Review configuration")
        ).to_be_enabled()
        page.mouse.move(0, 0)
        page.evaluate("document.fonts.ready")
        setup = setup_geometry(page)
        check_setup(setup)
        page.screenshot(path=output / "setup.png", animations="disabled")
        page.set_viewport_size({"width": REPORTED_SETUP_WIDTH, "height": 850})
        draft.scroll_into_view_if_needed()
        unchecked = setup_geometry(page)
        check_unchecked_setup(unchecked)
        browser.close()
    return dict(
        setup=setup,
        setup_unchecked=unchecked,
        first_run=dict(
            captured_at=utc(),
            scenario="Read a codebase",
            context=32768,
            reference_visible=True,
            ready=True,
            server_started=False,
        ),
    )


def capture(image, tag, target, draft, dest, *, paged_library=None):
    """Write screenshots only after a live file read, owner restart and key usage."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        tempfile.TemporaryDirectory() as vol,
    ):
        home = Path(tmp)
        folder = home / ".evoninfer/work/workspace"
        folder.parent.parent.mkdir(mode=0o700)
        folder.mkdir(mode=0o700, parents=True)
        receipt = "EV-" + secrets.token_hex(4).upper()
        (folder / "release.txt").write_text(
            "Verification receipt: " + receipt + "\n"
        )
        with mounted(image, Path(vol)) as engine:
            info = plistlib.loads(
                (engine.parents[1] / "Info.plist").read_bytes()
            )
            if "v" + info["CFBundleShortVersionString"] != tag:
                raise ValueError("Mounted UI has the wrong version")
            with serving(engine, target, draft, home) as connection:
                url, _ = connection.credentials()
                store = Store(home / ".evoninfer/workspace.sqlite3")
                profile = preferences.read(store)
                profile["profile"]["port"] = urlsplit(url).port
                preferences.save(store, profile)
                store.set("local_endpoint", url)
                # Each name shown in Usage represents an actual authenticated call.
                for name in ("Home desk", "Build runner"):
                    key = keys.issue(store, name)["key"]
                    Connection(url, key).request(
                        "/v1/chat/completions",
                        "POST",
                        {
                            "model": "qwen4-35b-a3b",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Reply with only the number 42.",
                                }
                            ],
                            "temperature": 0,
                            "reasoning_effort": "off",
                            "max_tokens": 64,
                        },
                        timeout=180,
                    )

                with (
                    console(engine, home, connection) as ticket,
                    sync_playwright() as pw,
                ):
                    browser = pw.webkit.launch()
                    page = browser.new_page(
                        viewport={"width": 1440, "height": 950},
                        locale="en-US",
                        color_scheme="dark",
                        reduced_motion="reduce",
                    )
                    agent = open_workspace(page, ticket)
                    check_conversation(
                        agent,
                        agent.locator("[contenteditable=true]").first,
                        "tools",
                        receipt,
                    )
                    output = home / "images"
                    output.mkdir()

                    def screen(role):
                        page.mouse.move(0, 0)
                        page.evaluate("document.fonts.ready")
                        if role != "server":
                            expect(page.locator("#toast")).to_have_text(
                                "", timeout=10_000
                            )
                        page.screenshot(
                            path=output / (role + ".png"), animations="disabled"
                        )

                    screen("work")
                    layout = {}
                    if version(tag) >= version("v0.5.0"):
                        agent.get_by_text(
                            "New Session", exact=True
                        ).first.click()
                        profile = connection.request("/nano/diagnostics")[
                            "engine_profile"
                        ]
                        standard = browser_dialog(
                            agent,
                            preset="Standard mode",
                            timeout_s=200,
                            page=page
                            if version(tag) > version("v0.5.0")
                            else None,
                        )
                        print("Standard browser receipt verified.", flush=True)
                        standard.update(
                            check_revocation(
                                page,
                                agent,
                                home,
                                engine.parent / "harness",
                                timeout_s=200,
                            )
                        )
                        layout["standard_browser"] = dict(
                            standard,
                            context=profile["context"],
                            dflash=profile["dflash"],
                        )
                        print(
                            "Standard browser revocation verified.", flush=True
                        )
                        helper = engine.parent / "harness"
                        layout["standard_computer_use"] = {
                            "work_method": native_dialog(
                                agent, home, helper, preset="Standard mode"
                            ),
                            "denial": check_native_denial(
                                agent, home, helper, preset="Standard mode"
                            ),
                        }
                        print(
                            "Standard Mac permissions and denial verified.",
                            flush=True,
                        )
                    activate(
                        page.get_by_role("button", name="Server", exact=True)
                    )
                    activate(page.locator('[data-page="overview"]').first)
                    page.get_by_role(
                        "heading", name="Server overview"
                    ).wait_for()
                    wait_for_idle(connection)
                    before = connection.request("/nano/diagnostics")[
                        "runtime_id"
                    ]
                    restart = page.get_by_role(
                        "button", name="Restart engine", exact=True
                    )
                    # A refresh can replace a focused button before Enter reaches
                    # it. Require one real click and observe its HTTP result as
                    # well as the independent worker identity change below.
                    with page.expect_response(
                        lambda response: (
                            urlsplit(response.url).path == "/api/engine/restart"
                            and response.request.method == "POST"
                        ),
                        timeout=90_000,
                    ) as request:
                        restart.click()
                    if not request.value.ok:
                        error = request.value.json().get("error", {})
                        raise ValueError(
                            f"Restart engine returned HTTP {request.value.status} "
                            f"({error.get('message', 'unknown error')})"
                        )
                    deadline = time.monotonic() + 90
                    after = before
                    while after == before and time.monotonic() < deadline:
                        try:
                            after = connection.request("/nano/diagnostics")[
                                "runtime_id"
                            ]
                        except ConnectionError:
                            pass  # The loopback listener is briefly unavailable.
                        if after == before:
                            time.sleep(0.2)
                    if before == after:
                        raise ValueError(
                            "Clicking Restart engine left the old runtime active"
                        )
                    restart.wait_for()
                    screen("server")
                    activate(page.locator('[data-page="usage"]').first)
                    activity = connection.request("/nano/usage/1")["keys"]
                    for name in ("Home desk", "Build runner"):
                        row = next(
                            item for item in activity if item["name"] == name
                        )
                        if row["requests"] < 1:
                            raise ValueError(f"No recorded request for {name}")
                        page.get_by_role(
                            "rowheader", name=re.compile(re.escape(name))
                        ).wait_for()
                    screen("usage")
                    page.set_viewport_size({"width": 390, "height": 844})
                    page.get_by_role(
                        "heading", name="Usage by key"
                    ).scroll_into_view_if_needed()
                    screen("usage-mobile")
                    if layout_roles(tag):
                        page.set_viewport_size({"width": 1280, "height": 850})
                        activate(page.locator('#sidebar [data-page="setup"]'))
                        page.get_by_label("Setup action").select_option("serve")
                        page.get_by_label("Weight package").select_option(
                            "MLX Q4"
                        )
                        draft_box = page.get_by_role(
                            "checkbox", name="Include DFlash2 draft weights"
                        )
                        expect(draft_box).to_be_enabled()
                        expect(
                            page.get_by_role(
                                "button", name="Review configuration"
                            )
                        ).to_be_enabled()
                        draft_box.scroll_into_view_if_needed()
                        layout["setup"] = setup_geometry(page)
                        check_setup(layout["setup"])
                        screen("setup")
                        page.set_viewport_size(
                            {"width": REPORTED_SETUP_WIDTH, "height": 850}
                        )
                        if draft_box.is_checked():
                            draft_box.press("Space")
                        expect(draft_box).not_to_be_checked()
                        expect(
                            page.get_by_role(
                                "button", name="Review configuration"
                            )
                        ).to_be_enabled()
                        layout["setup_unchecked"] = setup_geometry(page)
                        check_unchecked_setup(layout["setup_unchecked"])
                        page.set_viewport_size({"width": 1280, "height": 850})
                        activate(
                            page.locator('#sidebar [data-page="settings"]')
                        )
                        expect(
                            page.locator("#profile-form .settings-group").first
                        ).to_be_visible()
                        layout["settings"] = settings_surface(page)
                        check_settings(layout["settings"])
                        if version(tag) > version("v0.5.0"):
                            expect(
                                page.get_by_text(
                                    f"EvonWork {info['CFBundleShortVersionString']} · Build {info['CFBundleVersion']}",
                                    exact=True,
                                )
                            ).to_be_visible()
                        screen("settings")
                        if version(tag) >= version("v0.6.0"):
                            page.set_viewport_size(
                                {"width": 1440, "height": 950}
                            )
                            layout["selfcheck"] = check_selfcheck_export(
                                page, home, store, connection
                            )
                            screen("selfcheck")
                            print(
                                "Live self-check and JSON export verified.",
                                flush=True,
                            )
                    browser.close()
            if version(tag) >= version("v0.3.1"):
                layout["small_window_work"] = check_small_window(
                    engine,
                    home / "small-window",
                    target,
                    draft,
                    folder,
                    receipt,
                    automation=output
                    if version(tag) >= version("v0.4.0")
                    else None,
                    ordinary=version(tag) > version("v0.4.0"),
                    all_websites=version(tag) > version("v0.5.0"),
                )
            if paged_library:
                layout["paged_work"] = check_small_window(
                    engine,
                    home / "paged-work",
                    paged_library,
                    paged_library,
                    folder,
                    receipt,
                    paged_library=paged_library,
                )
            if version(tag) >= version("v0.7.0"):
                layout.update(
                    capture_first_setup(engine, home / "first-run", output)
                )
        dest.mkdir(exist_ok=True, parents=True)
        images = {}
        for path in sorted(output.glob("*.png")):
            raw = path.read_bytes()
            width, height = struct.unpack(">II", raw[16:24])
            images[path.stem] = dict(
                sha256=hashlib.sha256(raw).hexdigest(),
                width=width,
                height=height,
            )
            (dest / path.name).write_bytes(raw)
        manifest = dict(
            tag=tag,
            build=info["CFBundleVersion"],
            source=info["EvonSourceCommit"],
            dmg_sha256=sha256(image),
            captured_at=utc(),
            renderer="WebKit, signed client sidecar, one image pixel per CSS pixel",
            checks=dict(
                before_restart=before,
                after_restart=after,
                workspace_file_verified=True,
                usage_keys_seen=2,
                **layout,
            ),
            images=images,
        )
        (dest / "capture.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    for flag in ("image", "target", "draft", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--paged-library", type=Path)
    args = parser.parse_args()
    if args.tag == "v0.5.0" and not args.paged_library:
        parser.error(
            "--paged-library is required to qualify the first disk-backed Work release"
        )
    capture(
        args.image.resolve(),
        args.tag,
        args.target.resolve(),
        args.draft.resolve(),
        args.output,
        paged_library=args.paged_library.resolve()
        if args.paged_library
        else None,
    )
