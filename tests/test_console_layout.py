"""User-visible layout contracts for the Server setup form and workspace chrome."""

import os
import re
import sys
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from console_layout import (  # noqa: E402
    REPORTED_SETUP_WIDTH,
    check_settings,
    check_setup,
    check_unchecked_setup,
    settings_surface,
    setup_geometry,
)

CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
pytestmark = pytest.mark.browser


def open_page(page, system, name, width):
    page.goto(system.studio.launch_url())
    page.get_by_role("button", name="Server", exact=True).click()
    if width < 760:
        page.get_by_role("button", name="Toggle navigation").click()
    page.locator(f'#sidebar [data-page="{name}"]').click()


def capture(page, name):
    folder = os.environ.get("EVON_VISUAL_EVIDENCE")
    if folder:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        page.mouse.move(0, 0)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=path / (name + ".png"), animations="disabled")


def launch(pw, engine):
    browser = getattr(pw, engine)
    if engine == "chromium" and CHROME.is_file():
        return browser.launch(
            executable_path=os.environ.get("CHROMIUM_PATH", str(CHROME))
        )
    return browser.launch()


@pytest.mark.parametrize("engine,width", [("webkit", 375), ("chromium", 1280)])
def test_live_request_paths_and_idle_state(system, engine, width):
    system.store.record(
        "traces",
        {
            "id": "req_" + "a" * 32,
            "time": 1700000000000,
            "route": "/v1/chat/completions",
            "status": 200,
            "total_ms": 2300,
            "output_tokens": 7,
            "token_path": "TDDTHLC",
            "expert_path": [None] * 6 + [list(range(8))],
            "spans": [{"phase": "decode", "start_ms": 30, "end_ms": 2280}],
            "native": {"speculative_proposed": 7, "speculative_accepted": 5},
        },
    )
    items = [
        dict(
            id="req_" + str(i) * 32,
            phase="queue",
            elapsed_ms=2000 - i * 120,
            queue_ms=None,
            slot=None,
            committed=None,
            token_path="",
        )
        for i in range(1, 5)
    ]
    items[0].update(
        phase="inference",
        slot=0,
        queue_ms=12,
        committed=72,
        token_path="TDDDTLLL" * 8,
        expert_path=[None] * 62 + [list(range(248, 256)), None],
    )
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": width, "height": 900},
            color_scheme="dark" if width > 760 else "light",
        )
        try:
            page.route(
                "**/api/activity", lambda r: r.fulfill(json={"items": items})
            )
            open_page(page, system, "traces", width)
            page.get_by_role("button", name="Live", exact=True).click()
            active = page.locator("#live-requests")
            expect(active.locator(".flight-row")).to_have_count(4)
            expect(active.get_by_text("Queue", exact=True)).to_have_count(3)
            expect(active.locator(".token-strip i")).to_have_count(64)
            expect(active.locator(".token-strip i").first).to_have_attribute(
                "title", "Token 9 · Target"
            )
            expect(active.locator(".expert-row")).to_contain_text(
                "Token 71 · Final-layer experts"
            )
            expect(active.locator(".expert-row code")).to_have_text(
                "248 249 250 251 252 253 254 255"
            )
            expect(page.locator("#recent-paths")).to_contain_text(
                "5 / 7 proposals accepted"
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            assert page.locator(".flight-row").evaluate_all(
                "rows => rows.every(r => r.scrollWidth <= r.clientWidth + 1)"
            )
            capture(page, f"{engine}-activity-{width}")
            system.store.record(
                "traces",
                {
                    "id": items[0]["id"],
                    "time": 1700000005000,
                    "route": "/v1/responses",
                    "status": 200,
                    "total_ms": 2100,
                    "output_tokens": 72,
                    "token_path": items[0]["token_path"],
                },
            )
            items.clear()
            expect(active).to_contain_text("No active traces")
            expect(page.locator("#recent-paths")).to_contain_text(
                "72 output tokens", timeout=2500
            )
            page.locator("#recent-paths button", has_text="aaaaaaaa").click()
            page.locator(".expert-list summary").click()
            expect(page.locator(".expert-list .expert-row")).to_contain_text(
                "Token 7 · History"
            )
            page.keyboard.press("Escape")
            page.get_by_role("button", name="Swimlanes", exact=True).click()
            expect(page.locator(".swimlane")).to_be_visible()
            expect(active).to_have_count(0)
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
@pytest.mark.parametrize(
    "width", [1280, REPORTED_SETUP_WIDTH, 1024, 800, 390, 320]
)
def test_setup_checkbox_belongs_to_its_field(system, engine, width):
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": width, "height": 850},
            has_touch=width < 760,
            color_scheme="dark" if width in (1280, 390) else "light",
        )
        try:
            open_page(page, system, "setup", width)
            page.get_by_label("Setup action").select_option("serve")
            page.get_by_label("Weight package").select_option("MLX Q4")
            check = page.get_by_role(
                "checkbox", name="Include DFlash2 draft weights"
            )
            expect(check).to_be_enabled()
            label = check.locator("..")
            expect(
                page.get_by_role("button", name="Review configuration")
            ).to_be_enabled()
            expect(label).to_be_visible()
            capture(page, f"{engine}-setup-{width}")
            check_setup(setup_geometry(page))
            state = check.is_checked()
            label.get_by_text(
                "Include DFlash2 draft weights", exact=True
            ).click()
            expect(check).to_be_checked(checked=not state)
            check_setup(setup_geometry(page))
            check.focus()
            page.keyboard.press("Space")
            expect(check).to_be_checked(checked=state)
            if width == REPORTED_SETUP_WIDTH:
                if check.is_checked():
                    check.press("Space")
                expect(check).not_to_be_checked()
                expect(
                    page.get_by_role("button", name="Review configuration")
                ).to_be_enabled()
                check_unchecked_setup(setup_geometry(page))
                capture(page, f"{engine}-setup-unchecked-{width}")
                caption = label.locator("span")
                caption.evaluate(
                    "el => el.style.transform = 'translateY(40px)'"
                )
                with pytest.raises(ValueError, match="same row"):
                    check_setup(setup_geometry(page))
                caption.evaluate("el => el.style.removeProperty('transform')")
            page.get_by_label("Weight package").select_option("MLX Q3 text")
            expect(check).to_be_disabled()
            check_setup(setup_geometry(page))
            if width == 1280:
                # Make the real label wrap in its desktop grid cell. The adjacent
                # selector must keep its native height even when the row grows.
                assert label.locator("span").evaluate("""text => {
                    text.append(" for speculative decoding on this Mac. The model download "
                        + "stores both the target and the draft weights in the selected folder.");
                    const lines = document.createRange();
                    lines.selectNodeContents(text);
                    return lines.getClientRects().length >= 3;
                }""")
                check_setup(setup_geometry(page))
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_resource_estimate_preserves_the_next_field_and_keystrokes(
    system, engine
):
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(viewport={"width": 1024, "height": 850})
        try:
            open_page(page, system, "setup", 1024)
            page.get_by_label("Setup action").select_option("serve")
            page.get_by_label("Weight package").select_option("MLX Q4")
            review = page.get_by_role("button", name="Review configuration")
            expect(review).to_be_enabled()
            checkbox = page.get_by_role(
                "checkbox", name="Include DFlash2 draft weights"
            )
            pending = []
            page.route(
                "**/api/setup/review", lambda route: pending.append(route)
            )
            checkbox.press("Space")
            expect(review).to_be_disabled()
            field = page.get_by_label("Context window (tokens)")
            field.fill("32768")
            expect(field).to_be_focused()
            assert len(pending) == 1
            with page.expect_response("**/api/setup/review"):
                pending[0].continue_()
            expect(review).to_be_enabled()
            expect(field).to_be_focused()
            expect(field).to_have_value("32768")
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_local_engine_commands_and_settings_surface(system, engine):
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": 1280, "height": 850}, color_scheme="dark"
        )
        state = {"online": False, "restart_supported": False}

        def diagnostics(route):
            response = route.fetch()
            route.fulfill(response=response, json=response.json() | state)

        page.route("**/api/diagnostics", diagnostics)
        try:
            icons = []
            for online, restart, label, action in [
                (False, False, "Start engine", "start-local"),
                (True, True, "Restart engine", "quick-restart"),
                (True, False, "Engine settings", "engine-settings"),
            ]:
                state.update(online=online, restart_supported=restart)
                page.goto("about:blank")
                open_page(page, system, "setup", 1280)
                control = page.get_by_role("button", name=label, exact=True)
                expect(control).to_have_attribute("data-action", action)
                expect(page.locator(".status-label")).to_have_text(
                    "Server online" if online else "Server offline"
                )
                style = page.evaluate("""() => {
                    const e = document.querySelector(".engine-control");
                    const s=getComputedStyle(e);
                    return [s.backgroundColor, s.borderTopWidth, e.getBoundingClientRect().height];
                }""")
                assert style[:2] == ["rgba(0, 0, 0, 0)", "0px"], style
                assert 32 <= style[2] <= 36, style
                icons.append(control.locator("path").get_attribute("d"))
                if not online:
                    capture(page, f"{engine}-start-offline")
            assert len(set(icons)) == 3
            page.get_by_role("button", name="Engine settings").click()
            expect(
                page.get_by_role("heading", name="Settings", exact=True)
            ).to_be_visible()
            for tone in ("light", "dark"):
                page.locator("html").evaluate(
                    "(e, t) => e.dataset.tone = t", tone
                )
                check_settings(settings_surface(page))
                capture(page, f"{engine}-settings-{tone}")
        finally:
            browser.close()


@pytest.mark.parametrize(
    "engine,width,pressure",
    [("webkit", 390, 1), ("chromium", 1280, 1), ("webkit", 390, None)],
)
def test_customer_self_check(system, engine, width, pressure, monkeypatch):
    import json

    # Linux has no macOS pressure probe. Exercise both outcomes on every host.
    monkeypatch.setattr("evoninfer.memory.pressure", lambda: pressure)
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        try:
            page = browser.new_page(viewport=dict(width=width, height=900))
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            open_page(page, system, "reports", width)
            expect(
                page.get_by_role("heading", name="No reports yet")
            ).to_be_visible()
            page.get_by_role("button", name="Run preflight").click()
            report = page.locator(".report-main")
            expect(report).to_contain_text("Configuration only")
            expect(report).to_contain_text("Skipped")
            expect(report).to_contain_text("Hardware recommendation")
            system.backend.profile = dict(
                context=32768, experimental_window=True, recurrent_checkpoints=4
            )
            page.get_by_role("button", name="Run live check").click()
            expect(report).to_contain_text(
                "Verified on the current engine instance", timeout=12000
            )
            if pressure is None:
                expect(report).to_contain_text("Needs review")
                expect(report).to_contain_text(
                    "Unavailable. Check Activity Monitor"
                )
                expect(report).not_to_contain_text("Live tests passed")
            else:
                expect(report).to_contain_text("Live tests passed")
            expect(report).to_contain_text("Tool test requests")
            for label, value in (
                ("Experimental 32K window", "On"),
                ("Recurrent checkpoints", "4"),
            ):
                expect(
                    report.locator(".report-facts div")
                    .filter(has_text=label)
                    .locator("dd")
                ).to_have_text(value)
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            capture(page, f"{engine}-reports-{width}-{pressure}")
            history = page.locator(".report-history button")
            expect(history).to_have_count(2)
            history.last.click()
            expect(report).to_contain_text("Configuration only")
            page.get_by_text("Build and model revisions", exact=True).click()
            page.get_by_text("Preview exported JSON", exact=True).click()
            with page.expect_download() as saved:
                page.get_by_role("button", name="Export JSON").click()
            raw = saved.value.path().read_text()
            assert system.key not in raw
            assert json.loads(raw) == json.loads(
                report.locator("pre").inner_text()
            )
            assert json.loads(raw)["mode"] == "preflight"
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            history.first.click()
            system.api.runtime_id = "new-engine"
            page.get_by_role("button", name="Refresh", exact=True).click()
            expect(report).to_contain_text("Historical result")
            assert not errors
        finally:
            browser.close()


@pytest.mark.parametrize(
    "engine,width,route",
    [("webkit", 375, "responses"), ("chromium", 1280, "chat/completions")],
)
def test_strict_schema_in_playground(system, engine, width, route):
    import json

    system.store.set("local_endpoint", system.url)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(viewport={"width": width, "height": 860})
        page.set_default_timeout(7500)
        requests = []

        def observe(request):
            if request.method == "POST" and request.url.endswith(
                "/api/playground/" + route
            ):
                requests.append(request.post_data_json)

        page.on("request", observe)
        page.goto(system.studio.launch_url())
        page.get_by_role("button", name="Server", exact=True).click()
        page.get_by_role("button", name="Open Playground", exact=True).click()
        page.get_by_role("button", name="Agent tool", exact=True).click()
        page.locator("#pg-options summary").click()
        page.get_by_role(
            "combobox", name="API endpoint", exact=True
        ).select_option(route)
        fmt = page.get_by_role("combobox", name="Output format", exact=True)
        editor = page.get_by_label("Output schema", exact=True)
        expect(editor).to_be_hidden()
        fmt.select_option("json_schema")
        expect(editor).to_be_visible()
        schema = json.loads(editor.input_value())
        schema["properties"]["status"]["enum"] = ["passed", "failed"]
        editor.fill(json.dumps(schema))
        assert editor.evaluate(
            "el => el.getBoundingClientRect().right <= innerWidth && el.clientWidth >= 200"
        )
        editor.evaluate("el => el.scrollIntoView({block: 'center'})")
        capture(page, f"structured-{engine}-{width}")
        page.get_by_role("button", name="Send request").click()
        page.get_by_role("button", name="Return fixture result").click()
        expect(
            page.locator(".pg-answer").filter(has_text="ev-104-cedar")
        ).to_be_visible()
        initial, answer = requests
        assert "response_format" not in initial and "text" not in initial
        assert (
            initial["tools"] == answer["tools"]
            and answer["tool_choice"] == "none"
        )
        spec = (
            answer["response_format"]["json_schema"]
            if route == "chat/completions"
            else answer["text"]["format"]
        )
        assert spec["strict"] is True and spec["schema"] == schema
        page.reload()
        page.get_by_role("button", name="Server", exact=True).click()
        page.locator("#pg-options summary").click()
        expect(editor).to_have_value(json.dumps(schema))
        fmt.select_option("text")
        expect(editor).to_be_hidden()
        browser.close()


@pytest.mark.parametrize("engine,width", [("webkit", 375), ("chromium", 1280)])
def test_recorded_request_explains_measured_work(system, engine, width):
    record = dict(
        id="req_" + "b" * 32,
        time=1797782400000,
        route="/v1/responses",
        status=200,
        total_ms=4000,
        input_tokens=4096,
        output_tokens=72,
        queue_ms=100,
        decode_tps=80,
        native=dict(
            prefill_seconds=2.8,
            decode_seconds=0.9,
            reused_prefix_tokens=3072,
            new_prefill_tokens=1024,
            speculative_proposed=40,
            speculative_accepted=30,
        ),
        spans=[
            dict(phase="queue", start_ms=0, end_ms=100),
            dict(phase="prefill", start_ms=150, end_ms=2950),
            dict(phase="decode", start_ms=2950, end_ms=3850),
        ],
    )
    system.store.record("traces", record)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        try:
            page = browser.new_page(
                viewport=dict(width=width, height=890),
                color_scheme="dark" if width > 760 else "light",
            )
            page.set_default_timeout(6500)
            open_page(page, system, "overview", width)
            latest = page.get_by_role("region", name="Last recorded request")
            expect(latest).to_contain_text("Reading input")
            expect(
                latest.get_by_role(
                    "progressbar", name="Read input time in milliseconds"
                )
            ).to_have_attribute("value", "2800")
            latest.evaluate("el=>el.scrollIntoView({block:'center'})")
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth"
            )
            capture(page, f"server-request-{width}")
            latest.get_by_role("button", name="Inspect request").click()
            dialog = page.get_by_role("dialog")
            expect(dialog).to_contain_text("75% reused")
            expect(dialog).to_contain_text("30 accepted · 10 rejected")
            expect(
                dialog.get_by_text("speculative proposed", exact=True)
            ).not_to_be_visible()
            assert dialog.evaluate("el=>el.scrollWidth<=el.clientWidth+1")
            capture(page, f"server-cache-{width}")
            dialog.get_by_text("Native counters").click()
            expect(
                dialog.get_by_text("speculative proposed", exact=True)
            ).to_be_visible()
            page.keyboard.press("Escape")
            record.update(
                id="req_" + "c" * 32,
                status=400,
                error="context_length_exceeded",
                native=dict(
                    new_prefill_tokens=4020,
                    reused_prefix_tokens=4095,
                    speculative_proposed=1,
                    speculative_accepted=2,
                ),
            )
            system.store.record("traces", record)
            page.reload()
            expect(latest).to_contain_text("Shorten the conversation")
            expect(latest.get_by_text("No reading", exact=True)).to_have_count(
                2
            )
            latest.get_by_role("button", name="Inspect request").click()
            expect(dialog).to_contain_text("context_length_exceeded")
            expect(dialog.locator(".request-split")).to_have_count(0)
            page.keyboard.press("Escape")
            latest.get_by_role("button", name="Review profiles").click()
            expect(
                page.locator('#sidebar [data-page="profiles"]')
            ).to_have_attribute("aria-current", "page")
        finally:
            browser.close()


def test_history_failure_does_not_block_server(system):
    with sync_playwright() as pw:
        browser = launch(pw, "chromium")
        try:
            page = browser.new_page(viewport=dict(width=1280, height=850))
            page.set_default_timeout(6000)
            page.route(
                "**/api/traces",
                lambda r: r.fulfill(status=503, json={"error": "unavailable"}),
            )
            open_page(page, system, "overview", 1280)
            expect(page.locator(".request-overview")).to_contain_text(
                "Request history unavailable"
            )
            page.locator(".request-overview button").click()
            expect(page.locator("#main")).to_contain_text(
                "Request history unavailable"
            )
            expect(page.get_by_text("No recorded calls")).to_have_count(0)
            page.unroute("**/api/traces")
            page.get_by_role("button", name="Refresh", exact=True).click()
            expect(page.locator("#main")).not_to_contain_text(
                "Request history unavailable"
            )
        finally:
            browser.close()


@pytest.mark.parametrize("engine,width", [("webkit", 375), ("chromium", 1280)])
def test_daily_traffic_drilldown(system, engine, width, monkeypatch):
    from evoninfer import keys, usage

    now = 1797811200000
    clock = [now]
    monkeypatch.setattr(usage, "now_ms", lambda: clock[0])
    laptop = keys.issue(system.store, "Family laptop")
    desktop = keys.issue(system.store, "Office Mac")
    counter = system.api.usage
    for age, count in enumerate([7, 13, 4, 10, 0, 6, 3]):
        clock[0] = now - age * usage.DAY_MS
        for i in range(count):
            counter.record(
                laptop["id"] if i % 2 else desktop["id"],
                400 if age == 1 and i in (1, 3) else 200,
                {"input_tokens": 1200, "output_tokens": 46},
            )
        if age == 1:
            counter.record("denied", 401, {})
    clock[0] = now
    for i, status in enumerate([429, 503, 200]):
        system.store.record(
            "traces",
            dict(
                id="req_" + str(i) * 32,
                time=now - (usage.DAY_MS if i != 1 else 0) + 1000,
                status=status,
                total_ms=100,
                route="/v1/chat/completions",
                output_tokens=0,
            ),
        )
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": width, "height": 940},
            color_scheme="dark" if width > 760 else "light",
        )
        try:
            system.store.set(
                "workspace_tone", "light" if width < 760 else "dark"
            )
            open_page(page, system, "usage", width)
            bars = page.locator(".traffic-days button")
            expect(bars).to_have_count(7)
            expect(bars.nth(5)).to_have_attribute(
                "aria-label",
                re.compile("11 successful · 2 errors · 1 unauthorized"),
            )
            expect(page.locator(".usage-table tbody tr")).to_have_count(3)
            bars.nth(5).focus()
            page.keyboard.press("Enter")
            expect(bars.nth(5)).to_have_attribute("aria-pressed", "true")
            expect(bars.nth(5)).to_be_focused()
            expect(page.locator(".traffic-notes")).to_contain_text(
                "Family laptop had 2 errors in 6 requests"
            )
            expect(page.locator(".usage-table tbody tr")).to_have_count(2)
            expect(page.locator(".usage-table")).not_to_contain_text(
                "Connected now"
            )
            expect(page.locator(".usage-table .usage-errors")).to_have_text("2")
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            capture(page, f"server-usage-{width}")
            errors = page.locator('.traffic-notes [data-action="trace"]')
            expect(errors).to_have_count(1)
            expect(errors).to_contain_text("HTTP 429")
            errors.click()
            expect(page.get_by_role("dialog")).to_contain_text("429")
            page.keyboard.press("Escape")
            bars.nth(2).click()
            expect(page.locator(".traffic-notes")).to_contain_text(
                "No completed requests"
            )
            page.get_by_role("button", name="All days").click()
            expect(page.locator(".usage-table tbody tr")).to_have_count(3)
            page.get_by_role("button", name="30 days").click()
            expect(bars).to_have_count(30)
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            assert bars.evaluate_all(
                "rows=>rows.every(r=>r.scrollWidth<=r.clientWidth+1)"
            )
            page.get_by_role("button", name="Today", exact=True).click()
            expect(bars).to_have_count(0)
            expect(page.locator(".traffic-notes")).to_contain_text(
                f"{counter.snapshot(1)['totals']['requests']} successful"
            )

            def inconsistent(route):
                snapshot = counter.snapshot(7)
                snapshot["daily"][-1]["keys"][0]["requests"] += 1
                route.fulfill(json=snapshot)

            page.route("**/api/usage/7", inconsistent)
            page.get_by_role("button", name="7 days").click()
            expect(page.locator(".traffic-notes")).to_contain_text(
                f"{counter.snapshot(7)['totals']['requests'] - 2} successful"
            )
            expect(bars).to_have_count(0)
            page.locator(".traffic-notes").get_by_role(
                "button", name="Request traces"
            ).click()
            expect(
                page.locator('#sidebar [data-page="traces"]')
            ).to_have_attribute("aria-current", "page")
        finally:
            browser.close()


def test_overview_error_count_opens_today(system):
    system.store.set("local_endpoint", system.url)
    system.api.usage.record("owner", 400, {})
    with sync_playwright() as pw:
        browser = launch(pw, "chromium")
        page = browser.new_page(viewport={"width": 1280, "height": 850})
        try:
            open_page(page, system, "overview", 1280)
            page.get_by_role("button", name="1 error today").click()
            expect(
                page.get_by_role("button", name="Today", exact=True)
            ).to_have_attribute("aria-pressed", "true")
            expect(page.locator(".traffic-notes")).to_contain_text(
                "Owner key had 1 error"
            )
            expect(page.locator(".traffic-notes")).to_contain_text(
                "No matching errors"
            )
            expect(page.locator(".traffic-days")).to_have_count(0)
        finally:
            browser.close()
