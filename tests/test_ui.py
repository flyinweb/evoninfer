"""Exercise the same browser assets served by the native client."""

import json
import os
import shlex
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


@pytest.mark.browser
@pytest.mark.parametrize("width,touch", [(320, True), (1200, False)])
def test_compact_navigation_and_family_usage(system, width, touch):
    from evoninfer import keys

    system.store.set("local_endpoint", system.url)
    keys.issue(system.store, "Family tablet")
    with sync_playwright() as pw:
        chrome = os.environ.get("CHROMIUM_PATH") or (
            CHROME if Path(CHROME).is_file() else pw.chromium.executable_path
        )
        if not Path(chrome).is_file():
            pytest.skip("Install Chromium")
        with pw.chromium.launch(executable_path=chrome) as browser:
            page = browser.new_page(
                viewport={"width": width, "height": 820}, has_touch=touch
            )
            page.goto(system.studio.launch_url())
            switch = page.get_by_role(
                "navigation", name="Workspace", exact=True
            )
            work = switch.get_by_role("button", name="Work", exact=True)
            server = switch.get_by_role("button", name="Server", exact=True)
            expect(work).to_have_attribute("aria-pressed", "true")
            initial = switch.bounding_box()
            assert initial["x"] <= 16
            assert 140 <= initial["width"] <= 176
            assert work.evaluate("e => getComputedStyle(e).fontSize") == "13px"
            assert (
                work.locator("svg").count()
                == server.locator("svg").count()
                == 1
            )
            assert page.locator("#topbar").bounding_box()["height"] <= (
                44 if touch else 32
            )
            welcome = page.get_by_role("region", name="Welcome to EvonWork")
            expect(welcome).to_be_visible()
            welcome.get_by_role("button", name="Skip").click()
            expect(welcome).to_be_hidden()
            page.reload()
            expect(work).to_be_visible()
            expect(welcome).to_be_hidden()
            page.get_by_role(
                "button", name="Workspace guide", exact=True
            ).click()
            expect(welcome).to_be_visible()
            if touch:
                for button in (work, server):
                    box = button.bounding_box()
                    assert box["width"] >= 44 and box["height"] >= 44
            welcome.get_by_role(
                "button", name="Server Manage models, API keys and traces"
            ).click()
            expect(welcome).to_be_hidden()
            if touch:
                page.get_by_role("button", name="Toggle navigation").click()
            page.get_by_role("button", name="Usage", exact=True).click()
            family = page.get_by_role("row", name="Family tablet", exact=False)
            expect(family).to_be_visible()
            today = page.get_by_role("button", name="Today", exact=True)
            today.click()
            expect(today).to_have_attribute("aria-pressed", "true")
            work.click()
            server.click()
            expect(family).to_be_visible()
            assert switch.bounding_box()["x"] == initial["x"]
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            page.reload()
            expect(family).to_be_visible()
            page.get_by_role("button", name="Manage keys").click()
            expect(
                page.get_by_role("textbox", name="Application key name")
            ).to_be_visible()


@pytest.mark.browser
def test_native_guide_survives_sidecar_relaunch_and_keeps_playground_draft(
    system,
):
    from conftest import running

    from evoninfer.studio import StudioServer

    with sync_playwright() as pw, pw.chromium.launch() as browser:
        page = browser.new_page(viewport={"width": 960, "height": 720})
        page.add_init_script(
            "window.webkit = { messageHandlers: { evonWorkspaceMode: {"
            "postMessage: value => window.workspaceToolbar = value } } };"
        )
        page.goto(system.studio.launch_url())
        welcome = page.get_by_role("region", name="Welcome to EvonWork")
        expect(welcome).to_be_visible()
        expect(page.locator("#topbar")).to_be_hidden()
        with page.expect_response("**/api/settings/workspace-guide"):
            welcome.get_by_role(
                "button", name="Server Manage models, API keys and traces"
            ).click()
        page.get_by_role("button", name="Open Playground", exact=True).click()
        prompt = page.locator("#pg-prompt")
        prompt.fill("Keep this unfinished draft.")
        expect(welcome).to_be_hidden()
        change = "(mode) => window.dispatchEvent(new CustomEvent('evon-workspace-mode', {detail:mode}))"
        page.evaluate(change, "bot")
        expect(page.locator("#topbar")).to_be_hidden()
        page.evaluate(change, "server")
        expect(prompt).to_have_value("Keep this unfinished draft.")
        with running(StudioServer(0, system.url)) as relaunched:
            page.goto(relaunched.launch_url())
            expect(
                page.get_by_role("heading", name="Server overview")
            ).to_be_visible()
            page.get_by_role(
                "button", name="Open Playground", exact=True
            ).click()
            expect(page.locator("#pg-prompt")).to_be_visible()
            expect(welcome).to_be_hidden()
            page.evaluate(
                "window.dispatchEvent(new Event('evon-workspace-guide'))"
            )
            expect(welcome).to_be_visible()
            page.keyboard.press("Escape")
            expect(welcome).to_be_hidden()


@pytest.mark.browser
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_grading_consent_label_and_checkbox_share_a_row(system, engine):
    with sync_playwright() as driver:
        browser_type = getattr(driver, engine)
        if not Path(browser_type.executable_path).is_file():
            pytest.skip(f"Install the Playwright {engine} browser")
        with browser_type.launch() as browser:
            page = browser.new_page(viewport={"width": 1260, "height": 780})
            page.goto(system.studio.launch_url())
            page.get_by_role("button", name="Server", exact=True).click()
            page.get_by_role("button", name="Overview", exact=True).click()
            page.get_by_role("button", name="New evaluation").click()
            page.get_by_role(
                "combobox", name="Dataset", exact=True
            ).select_option("aider-python")
            caption = page.get_by_text(
                "Allow code grading for this run", exact=True
            )
            checkbox = page.get_by_role(
                "checkbox", name="Allow code grading for this run"
            )
            expect(checkbox).not_to_be_checked()
            assert checkbox.evaluate("e => e.validity.valueMissing")
            for width in (1260, 390, 320):
                page.set_viewport_size({"width": width, "height": 780})
                control, label = checkbox.bounding_box(), caption.bounding_box()
                assert control["x"] + control["width"] <= label["x"]
                assert (
                    label["y"]
                    <= control["y"] + control["height"] / 2
                    <= label["y"] + label["height"]
                )
                assert label["x"] + label["width"] <= width
            caption.click()
            expect(checkbox).to_be_checked()
            checkbox.press("Space")
            expect(checkbox).not_to_be_checked()


@pytest.mark.browser
def test_live_conversation_survives_reload_and_inspector_eviction(
    system, monkeypatch
):
    import threading

    release = threading.Event()
    execute = system.backend.execute
    received = []
    monkeypatch.setattr(
        system.backend, "stream_plan", lambda p, emit: (p, emit), raising=False
    )

    def generate(plan):
        body, emit = plan
        received.append(body)
        emit("content", "4")
        if not release.wait(5):
            raise TimeoutError("The browser never painted the partial answer")
        return execute(body)

    monkeypatch.setattr(system.backend, "execute", generate)
    with sync_playwright() as pw:
        executable = os.environ.get("CHROMIUM_PATH") or (
            CHROME if Path(CHROME).is_file() else pw.chromium.executable_path
        )
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with playwright install chromium")
        browser = pw.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page()
        page.goto(system.studio.launch_url())
        page.get_by_role("button", name="Server", exact=True).click()
        page.get_by_role("button", name="Open Playground", exact=True).click()
        page.locator("#pg-prompt").fill("First message")
        page.get_by_role("button", name="Send request").click()
        page.locator(".pg-answer").get_by_text("4", exact=True).wait_for()
        assert page.get_by_role("button", name="Stop receiving").is_visible()
        scope = page.get_by_label("Inspected request")
        scope.focus()
        expect(scope).to_be_focused()
        scope.evaluate("el => window.selectedRequestControl = el")
        release.set()
        page.get_by_role("button", name="Send request").wait_for()
        expect(scope).to_be_focused()
        assert scope.evaluate("el => el === window.selectedRequestControl")
        for i in range(2, 14):
            page.locator("#pg-prompt").fill(f"Message {i}")
            page.get_by_role("button", name="Send request").click()
            page.get_by_role("button", name="Send request").wait_for()
        assert page.locator(".pg-turn").count() == 13
        assert (
            page.get_by_label("Inspected request").locator("option").count()
            == 13
        )
        page.reload()
        page.locator(".pg-transcript").wait_for()
        assert page.locator(".pg-turn").count() == 13
        assert page.locator(".pg-answer").count() == 13
        page.locator("#pg-prompt").fill("Continue")
        page.get_by_role("button", name="Send request").click()
        page.get_by_role("button", name="Send request").wait_for()
        assert len(received[-1]["messages"]) == 27
        assert received[-1]["user"] == received[0]["user"]
        assert received[-1]["messages"][:2] == [
            {"role": "user", "content": "First message"},
            {"role": "assistant", "content": "42"},
        ]
        page.get_by_role("button", name="New session").click()
        page.get_by_label("Your message").wait_for()
        page.reload()
        page.get_by_label("Your message").wait_for()
        assert page.locator(".pg-turn").count() == 0
        page.locator("#pg-prompt").fill("Fresh")
        page.get_by_role("button", name="Send request").click()
        page.get_by_role("button", name="Send request").wait_for()
        assert len(received[-1]["messages"]) == 1
        assert received[-1]["user"] != received[0]["user"]
        page.route(
            "**/api/playground/chat/completions",
            lambda route: route.fulfill(
                content_type="text/event-stream",
                body='data: {"choices":[{"delta":{"reasoning_content":"Working"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                "data: [DONE]\n\n",
            ),
        )
        page.get_by_label("Follow-up message").fill("Try this question")
        page.get_by_role("button", name="Send request").click()
        expect(page.get_by_role("alert")).to_contain_text("before answering")
        assert page.locator("#pg-prompt").input_value() == "Try this question"
        saved = page.evaluate(
            "async () => (await fetch('/api/playground/session')).json()"
        )
        assert not saved["session"]["turns"][0]["committed"]
        browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("viewport", [(1360, 900), (390, 844)])
def test_studio_workflow(system, viewport):
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as p:
        executable = os.environ.get("CHROMIUM_PATH") or (
            CHROME if Path(CHROME).is_file() else p.chromium.executable_path
        )
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with playwright install chromium")
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(
            viewport={"width": viewport[0], "height": viewport[1]}
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(system.studio.launch_url())
        page.get_by_role("button", name="Server", exact=True).click()
        page.get_by_role("button", name="Open Playground", exact=True).click()
        page.get_by_role("heading", name="Playground", exact=True).wait_for()
        assert page.title().endswith("EvonWork")
        if viewport[0] < 760:
            for width in (1280, 1920, 2560):
                page.set_viewport_size({"width": width, "height": 960})
                panel = page.locator("#pg-inspector")
                expect(panel).to_be_visible()
                assert (
                    panel.bounding_box()["x"] + panel.bounding_box()["width"]
                    <= width
                )
            page.set_viewport_size(
                {"width": viewport[0], "height": viewport[1]}
            )
            expect(page.locator("#pg-inspector")).to_be_hidden()
        assert page.locator("#sidebar .brand b").text_content() == "EvonWork"
        assert "ticket=" not in page.url
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth"
        )
        page.emulate_media(
            color_scheme="dark", contrast="more", reduced_motion="reduce"
        )
        assert (
            page.locator("#topbar").evaluate(
                "el => getComputedStyle(el).backdropFilter"
            )
            == "none"
        )
        assert page.locator("#studio-scene").is_hidden()
        page.emulate_media(
            color_scheme="light",
            contrast="no-preference",
            reduced_motion="no-preference",
        )
        if viewport[0] >= 991:
            grip = page.get_by_role("button", name="Move inspector")
            original = page.locator("#pg-inspector").bounding_box()
            grip.focus()
            page.keyboard.press("ArrowLeft")
            moved = page.locator("#pg-inspector").bounding_box()
            assert moved["x"] == pytest.approx(original["x"] - 8)
            page.keyboard.press("Home")
            assert page.locator("#pg-inspector").bounding_box()[
                "x"
            ] == pytest.approx(original["x"])
            prompt = page.get_by_label("Your message")
            prompt.fill("Unsent draft")
            page.set_viewport_size({"width": 850, "height": viewport[1]})
            page.locator("#pg-inspector").wait_for(state="hidden")
            page.set_viewport_size(
                {"width": viewport[0], "height": viewport[1]}
            )
            page.locator("#pg-inspector").wait_for()
            assert prompt.input_value() == "Unsent draft"

        def go(name):
            if viewport[0] < 760:
                page.get_by_role("button", name="Toggle navigation").click()
            page.locator("#sidebar").get_by_role(
                "button", name=name, exact=True
            ).click()

        page.get_by_role("button", name="GSM8K", exact=True).click()
        page.get_by_text("Loaded GSM8K case", exact=False).wait_for()
        assert "ducks" in page.get_by_label("Your message").input_value()
        page.get_by_role("button", name="Agent tool", exact=True).click()
        page.get_by_role("button", name="Send request").click()
        page.get_by_role("button", name="Return fixture result").wait_for()
        page.get_by_role("button", name="Return fixture result").click()
        page.locator(".pg-answer").filter(has_text="ev-104-cedar").wait_for()
        inspector = page.get_by_role("button", name="Inspector", exact=True)
        if viewport[0] < 991:
            assert inspector.get_attribute("aria-expanded") == "false"
            inspector.click()
        page.keyboard.press("Control+Alt+0")
        assert page.locator("#pg-inspector").is_hidden()
        page.keyboard.press("Control+Alt+0")
        assert page.get_by_label("Inspected request").evaluate(
            "el => document.activeElement === el"
        )
        page.get_by_role("button", name="Trace", exact=True).click()
        page.get_by_role("heading", name="Execution timeline").wait_for()
        page.get_by_role("button", name="Full request trace").click()
        page.get_by_role("heading", name="Request inspection").wait_for()
        page.get_by_role("button", name="Close dialog").click()
        page.get_by_role("button", name="Request", exact=True).click()
        page.get_by_label("Inspected request").select_option("1")
        assert "read_ci_run" in page.get_by_label("Request body").inner_text()
        page.get_by_role("button", name="Response", exact=True).click()
        assert "data: [DONE]" in page.get_by_label("Response body").inner_text()
        page.get_by_role("button", name="New session").click()
        expect(page.locator(".pg-turn")).to_have_count(0)
        page.get_by_text("Request options", exact=True).click()
        page.get_by_label("API endpoint").select_option("responses")
        page.get_by_label("Stream response").uncheck()
        page.get_by_label("Record this trace").uncheck()
        page.get_by_label("Your message").fill("What's 6 × 7?")
        page.get_by_role("button", name="API debug").click()
        raw = page.get_by_label("Request JSON")
        assert "What's 6 × 7?" in raw.input_value()
        raw.fill('{"input":"What is 6 × 7?","stream":false}')
        with page.expect_response("**/api/playground/responses") as reply:
            page.get_by_role("button", name="Send request").click()
        assert reply.value.ok, reply.value.text()
        page.locator(".pg-answer").filter(has_text="42").wait_for()
        page.get_by_role("button", name="Response", exact=True).click()
        assert "response" in page.get_by_label("Response body").inner_text()
        page.get_by_role("button", name="Trace", exact=True).click()
        page.get_by_text("Recording was off for this call.").wait_for()
        raw.fill("{")
        page.get_by_role("button", name="Send request").click()
        assert (
            page.get_by_label("Inspected request").locator("option").count()
            == 2
        )
        raw.fill('{"input":[]}')
        page.get_by_role("button", name="Send request").click()
        page.get_by_role("alert").filter(has_text="Provide text").wait_for()
        go("Overview")
        go("Playground")
        assert page.get_by_label("Request JSON").input_value() == '{"input":[]}'
        decoded = page.evaluate(r"""async () => {
            const {receive,curlCommand}=await import('/playground-protocol.js');
            const frame='data: '+JSON.stringify({choices:[{delta:{content:'café 你好'}}]})+'\r\n\r\ndata: [DONE]\r\n\r\n';
            const bytes=new TextEncoder().encode(frame);
            const stream=new ReadableStream({start(c){for(const byte of bytes)c.enqueue(Uint8Array.of(byte));c.close();}});
            const run={endpoint:'chat/completions',calls:[],text:'',wire:''};
            await receive(run,new Response(stream,{headers:{'Content-Type':'text/event-stream'}}),()=>{});
            return [run.text,run.terminal,curlCommand('http://localhost:18767/v1','responses',{input:"What's next?"},true)];
        }""")
        assert decoded[:2] == ["café 你好", True]
        assert json.loads(shlex.split(decoded[2].replace("\\\n", " "))[-1]) == {
            "input": "What's next?"
        }
        assert system.key not in decoded[2]
        page.get_by_role("button", name="New session").click()
        system.backend.resume.clear()
        system.backend.entered.clear()
        page.get_by_label("Your message").fill("Wait for a response")
        page.keyboard.press("Control+Enter")
        assert system.backend.entered.wait(3)
        page.get_by_role("button", name="Stop receiving").click()
        page.get_by_role("alert").filter(
            has_text="Stopped receiving"
        ).wait_for()
        system.backend.resume.set()
        go("Datasets")
        page.get_by_role("button", name="Create dataset").click()
        page.get_by_label("Name", exact=True).fill("Browser suite")
        page.get_by_label("Dataset ID").fill("browser-suite")
        page.get_by_label("Prompt").fill("Return 42")
        page.get_by_label("Expected answer").fill("42")
        page.get_by_role("button", name="Save dataset").click()
        page.get_by_role("button", name="Browser suite").wait_for()
        page.get_by_role("textbox", name="Search datasets").fill("browser")
        assert page.locator("#matches .dataset-tile").count() == 1
        page.get_by_role("button", name="Browser suite").click()
        page.get_by_role("button", name="Export JSON").click()
        assert '"browser-suite"' in page.locator("#export-json").input_value()
        page.get_by_role("button", name="Close dialog").click()
        go("Request traces")
        page.get_by_role("switch", name="Record API calls").check()
        page.locator("#trace-switch:checked:enabled").wait_for()
        go("Evaluation runs")
        page.get_by_role("button", name="New evaluation").click()
        page.get_by_role("combobox", name="Dataset", exact=True).select_option(
            "browser-suite"
        )
        system.backend.entered.clear()
        system.backend.resume.clear()
        page.get_by_role("button", name="Start evaluation").click()
        assert system.backend.entered.wait(3)
        page.get_by_role("heading", name="Browser suite").wait_for()
        page.get_by_role("button", name="Refresh result").click()
        page.get_by_text("0 / 1", exact=True).first.wait_for()
        details = page.locator("#dialog details").first
        details.locator("summary").click()
        system.backend.resume.set()
        page.get_by_text("1 / 1", exact=True).first.wait_for()
        assert details.get_attribute("open") is not None
        page.get_by_role("button", name="Close dialog").click()
        go("Request traces")
        page.get_by_role("button", name="Refresh", exact=True).click()
        page.locator(".trace-id").first.click()
        page.get_by_role("heading", name="Request inspection").wait_for()
        page.get_by_role("heading", name="Request timing").wait_for()
        page.get_by_role("button", name="Close dialog").click()
        go("Hardware & cache")
        page.get_by_role("heading", name="Metal & KV").wait_for()
        go("Connection")
        page.get_by_role("button", name="Test & connect").click()
        page.get_by_text("Connected to inference server.").wait_for()
        go("Settings")
        # Only the rounded settings group paints a surface over the workspace.
        transparent = "rgba(0, 0, 0, 0)"
        for selector in (".preferences", "#profile-form", ".profile-actions"):
            wrapper = page.locator(selector)
            expect(wrapper).to_have_css("background-color", transparent)
            expect(wrapper).to_have_css("background-image", "none")
        group = page.locator(".preferences .settings-group").first
        expect(group).not_to_have_css("background-color", transparent)
        page.emulate_media(contrast="more")
        expect(group).to_have_css("backdrop-filter", "none")
        expect(page.locator("#studio-scene")).to_be_hidden()
        page.emulate_media(contrast="no-preference")
        page.get_by_role("button", name="Appearance", exact=True).click()
        material = page.locator("#workspace-material")
        material.select_option("solid")
        page.locator("html[data-material=solid]").wait_for(state="attached")
        page.reload()
        page.locator("html[data-material=solid]").wait_for(state="attached")
        page.get_by_role("button", name="Appearance", exact=True).click()
        assert material.input_value() == "solid"
        expect(group).to_have_css("backdrop-filter", "none")
        assert (
            page.locator("#topbar").evaluate(
                "el => getComputedStyle(el).backdropFilter"
            )
            == "none"
        )
        material.select_option("system")
        page.locator("html[data-material=system]").wait_for(state="attached")
        page.get_by_role("button", name="Memory & cache", exact=True).click()
        budget = page.get_by_role(
            "spinbutton", name="Total engine budget", exact=False
        )
        budget.fill("65536")
        page.get_by_role("button", name="Save settings").click()
        page.get_by_text("Settings saved for the next engine start.").wait_for()
        assert (
            system.store.setting("engine_preferences")["profile"]["total_mib"]
            == 65536
        )
        page.get_by_role("button", name="Recording", exact=True).click()
        page.get_by_role("button", name="Open request traces").click()
        page.get_by_role("button", name="Swimlanes").click()
        page.get_by_role(
            "button", name="Inspect request", exact=False
        ).first.click()
        page.get_by_role("heading", name="Execution timeline").wait_for()
        page.get_by_role("button", name="Close dialog").click()
        page.keyboard.press("Control+,")
        page.get_by_role("heading", name="Settings", exact=True).wait_for()
        page.get_by_role("button", name="Access", exact=True).click()
        page.get_by_role("textbox", name="Application key name").fill(
            "Research client"
        )
        page.get_by_role("button", name="Generate key").click()
        page.get_by_role("heading", name="Application key created").wait_for()
        assert page.locator("#issued-key").input_value().startswith("evk_")
        page.get_by_role("button", name="Done", exact=True).click()
        assert page.locator("#issued-key").count() == 0
        page.get_by_role("button", name="Revoke", exact=True).click()
        page.get_by_role("button", name="Revoke key", exact=True).click()
        page.get_by_text("Application key revoked.").wait_for()
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth"
        )
        assert not errors
        browser.close()
