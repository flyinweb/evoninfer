"""Follow the shared desktop and browser wizard with keyboard-accessible controls."""

import json
import os
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright
from test_model_transfer import mirror as _mirror

from evoninfer import work_access

mirror_fixture = _mirror

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


@pytest.mark.browser
@pytest.mark.parametrize("width", [1920, 390])
def test_choose_review_and_verify(system, width, contrast_ratio):
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as p:
        executable = os.environ.get("CHROMIUM_PATH") or (
            CHROME if Path(CHROME).is_file() else p.chromium.executable_path
        )
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with playwright install chromium")
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(viewport={"width": width, "height": 880})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(system.studio.launch_url())
        page.get_by_role("button", name="Server", exact=True).click()
        page.get_by_role(
            "heading", name="Server overview", exact=True
        ).wait_for()
        if width < 760:
            page.get_by_role("button", name="Toggle navigation").click()
        page.get_by_role("button", name="Model setup", exact=True).click()
        action = page.get_by_label("Setup action")
        expect(action).to_have_value("verify")
        action.select_option("download")
        page.get_by_label("Weight package").select_option("MLX Q3 text")
        connections = page.get_by_label("Download connections")
        expect(connections).to_have_value("4")
        connections.select_option("7")
        page.get_by_text("Compare all 14 weight packages").click()
        selection = page.locator(".setup-selected td").first
        for tone in ("light", "dark"):
            page.locator("html").evaluate(
                "(n, tone) => n.dataset.tone = tone", tone
            )
            assert contrast_ratio(selection) >= 4.5
            assert (
                contrast_ratio(
                    page.locator("select[name=variant] option:checked")
                )
                >= 4.5
            )
        card = page.locator(".setup-card").bounding_box()
        assert width - (card["x"] + card["width"]) <= 36
        expect(
            page.get_by_role(
                "row", name="Original BF16", exact=False
            ).get_by_role("cell", name="Download only")
        ).to_be_visible()
        page.get_by_role("button", name="Review configuration").click()
        expect(
            page.get_by_role("heading", name="MLX Q3 text", exact=True)
        ).to_be_visible()
        expect(
            page.get_by_text("Up to 7 connections", exact=True)
        ).to_be_visible()
        page.locator(".setup-detail summary").first.click()
        expect(page.get_by_role("columnheader", name="Action")).to_be_visible()
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth"
        )
        assert system.store.setting("setup_job", None) is None
        page.get_by_role("button", name="Back to choices").click()
        action.select_option("serve")
        page.get_by_label("Weight package").select_option("MLX Q4")
        draft = page.get_by_label("Include DFlash2 draft weights")
        draft.check()
        profile = page.get_by_label("Agent profile")
        expect(profile).to_have_value("default")
        profile.select_option("throughput")
        page.get_by_role("button", name="Review configuration").click()
        expect(
            page.get_by_text("Agent throughput · target-verified proposals")
        ).to_be_visible()
        page.get_by_role("button", name="Back to choices").click()
        expect(profile).to_have_value("throughput")
        draft.uncheck()
        expect(profile).to_have_count(0)
        draft.check()
        expect(profile).to_have_value("default")
        page.get_by_label("Setup action").select_option("verify")
        page.get_by_role("button", name="Review configuration").click()
        page.get_by_role("button", name="Run verification").click()
        expect(page.get_by_role("heading", name="Engine ready")).to_be_visible(
            timeout=8000
        )
        expect(
            page.get_by_text("Verified tool, status and receipt", exact=True)
        ).to_be_visible()
        page.get_by_role("button", name="Open Playground").click()
        expect(page.get_by_label("Your message")).to_be_visible()
        assert not errors
        browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("width", [390, 1280])
def test_16gb_mac_review_shows_system_reserve_and_recovery(
    system, width, monkeypatch
):
    from evoninfer import setup_plan, setup_runtime

    system.store.set("local_endpoint", system.url)
    monkeypatch.setattr(
        setup_plan.hardware,
        "identity",
        lambda: dict(
            arch="arm64",
            os="macOS 26.6.2",
            chip="Apple M2",
            gpu_cores=8,
            ram_bytes=16 << 30,
        ),
    )
    monkeypatch.setattr(
        setup_runtime,
        "installation",
        lambda: dict(
            available=True,
            gguf_available=True,
            reader_features=dict(compact=True, prefill=True, feedback=True),
            sparse_rows=True,
            minimum="15.0",
            dependencies=False,
        ),
    )
    monkeypatch.setattr(setup_runtime, "occupied", lambda port: False)
    monkeypatch.setattr(setup_plan.memory, "pressure", lambda: 1)
    with sync_playwright() as pw:
        browser = pw.webkit.launch()
        page = browser.new_page(viewport=dict(width=width, height=850))
        try:
            page.goto(system.studio.launch_url())
            page.get_by_role("button", name="Server", exact=True).click()
            if width < 760:
                page.get_by_role("button", name="Toggle navigation").click()
            page.get_by_role("button", name="Model setup", exact=True).click()
            page.get_by_label("Setup action").select_option("serve")
            expect(page.get_by_label("Weight package")).to_have_value(
                "GGUF UD-IQ1_S"
            )
            status = page.locator(".setup-readiness")
            expect(status).to_contain_text(
                "16 GiB installed · 12 GiB engine limit · 4 GiB for macOS and apps"
            )
            expect(status).to_contain_text("Ready to prepare")
            expect(status).to_contain_text("Splash PLE 64 MiB")
            expect(status).to_contain_text("22/25 on Apple M2 Max")
            expect(status).to_contain_text("Newly missed 1, recovered 2")
            kernel = page.get_by_label("Inference kernel")
            expect(kernel).to_have_value("auto")
            expect(
                page.get_by_text("Compact prefill · Joined", exact=False)
            ).to_be_visible()
            scenes = page.locator(".setup-scenes")
            expect(scenes).to_contain_text("30.07 and 30.12")
            repo = scenes.get_by_role("button", name="Read a codebase")
            repo.focus()
            repo.press("Space")
            expect(repo).to_have_attribute("aria-pressed", "true")
            expect(kernel).to_have_value("cold-32k")
            expect(scenes).to_contain_text("45.71 s")
            expect(scenes).to_contain_text("96 GiB")
            expect(scenes).to_contain_text("billing limits")
            if folder := os.environ.get("EVON_VISUAL_EVIDENCE"):
                Path(folder).mkdir(parents=True, exist_ok=True)
                scenes.screenshot(path=Path(folder) / f"use-case-{width}.png")
            assert scenes.evaluate("el => el.scrollWidth <= el.clientWidth")
            context = page.get_by_label("Context window (tokens)")
            expect(context).to_have_value("32768")
            edit = scenes.get_by_role("button", name="Iterative coding")
            edit.click()
            expect(kernel).to_have_value("branch-32k")
            expect(scenes).to_contain_text("27,255 tokens")
            page.get_by_role("button", name="Review configuration").click()
            expect(scenes).to_contain_text("Iterative coding")
            expect(scenes).to_contain_text("48.58 s")
            page.get_by_role("button", name="Back to choices").click()
            context.fill("16384")
            context.press("Tab")
            expect(status).to_contain_text("exactly 32,768")
            expect(scenes).to_contain_text("Custom settings")
            expect(scenes).not_to_contain_text("48.58 s")
            scenes.get_by_role("button", name="Everyday work").click()
            expect(kernel).to_have_value("auto")
            expect(scenes).to_contain_text("30.07 and 30.12")
            kernel.select_option("recirculation")
            expect(
                page.get_by_text("Two passes per token", exact=False)
            ).to_be_visible()
            expect(status).to_contain_text("Recirculation")
            expect(status).not_to_contain_text("22/25")
            kernel.select_option("standard")
            expect(status).not_to_contain_text("Recirculation")
            expect(
                page.get_by_text("Compact prefill · Joined", exact=False)
            ).to_have_count(0)
            kernel.select_option("auto")
            expect(status).to_contain_text("22/25 on Apple M2 Max")
            page.get_by_role("button", name="Run preflight").click()
            report = page.locator(".setup-report").first
            expect(report).to_contain_text("Model integrity")
            expect(report).to_contain_text("skipped")
            with page.expect_download() as exported:
                page.get_by_role("button", name="Export JSON").first.click()
            downloaded = exported.value.path().read_text()
            assert system.key not in downloaded
            assert (
                json.loads(downloaded)["selection"]["use_case"]
                == "Everyday work"
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            page.get_by_role("button", name="Local tuning").click()
            page.get_by_role("button", name="Enable tuning").click()
            expect(
                page.get_by_role("button", name="Freeze tuning")
            ).to_be_visible()
            expect(
                page.get_by_role("button", name="Review profile")
            ).to_have_count(3)
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            page.get_by_role("button", name="Review profile").last.click()
            selector = page.get_by_label("Inference kernel")
            expect(selector).to_have_value("cpu")
            selector.select_option("cpu")
            expect(status).to_contain_text("CPU")
            expect(status).not_to_contain_text("22/25")
            selector.select_option("auto")
            package = page.get_by_label("Weight package")
            package.select_option("GGUF UD-IQ2_XXS")
            expect(status).to_contain_text("needs at least 16 GiB")
            draft = page.get_by_label("Include DFlash2 draft weights")
            draft.check()
            expect(page.get_by_label("Agent profile")).to_have_count(0)
            package.select_option("GGUF UD-IQ1_S")
            expect(draft).not_to_be_checked()
            expect(draft).to_be_disabled()
            expect(status).to_contain_text("Splash PLE 64 MiB")
            page.get_by_role("button", name="Review configuration").click()
            expect(
                page.get_by_text("19.81 GiB", exact=True).first
            ).to_be_visible()
            page.get_by_role("button", name="Back to choices").click()
            page.get_by_label("Engine budget (MiB)").fill("11264")
            page.get_by_label("Engine budget (MiB)").press("Tab")
            expect(status).to_contain_text("Cannot start this configuration")
            expect(repo).to_be_disabled()
            expect(repo).to_contain_text("Allow 12 GiB")
            expect(scenes).not_to_contain_text("30.07")
            page.get_by_role("button", name="Review configuration").click()
            expect(
                page.get_by_text("Run this experimental", exact=False)
            ).to_have_count(0)
            page.get_by_role("button", name="Review download only").click()
            expect(status).to_contain_text("Download only")
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            assert system.store.setting("setup_job", None) is None
        finally:
            browser.close()


@pytest.mark.browser
def test_work_permissions_add_remove_site_without_model_or_system_grants(
    system, monkeypatch
):
    state = system.studio.bot.status()
    monkeypatch.setattr(
        system.studio.bot,
        "status",
        lambda: {**state, "browser_plugin": True, "workspace": ""},
    )
    with sync_playwright() as pw:
        browser = pw.webkit.launch()
        page = browser.new_page(viewport=dict(width=390, height=850))
        try:
            page.goto(system.studio.launch_url())
            page.get_by_role(
                "button", name="Work permissions", exact=True
            ).click()
            all_sites = page.get_by_role("button", name="All websites")
            ask = page.get_by_role("button", name="Ask first")
            expect(all_sites).to_have_attribute("aria-pressed", "true")
            field = page.get_by_label("Website", exact=True)
            expect(field).to_have_count(0)
            ask.click()
            expect(ask).to_have_attribute("aria-pressed", "true")
            field.fill("example.com")
            page.get_by_role("button", name="Add website").click()
            expect(page.locator("#dialog code")).to_have_text(
                "https://example.com"
            )
            all_sites.click()
            expect(field).to_have_count(0)
            ask.click()
            expect(page.locator("#dialog code")).to_have_text(
                "https://example.com"
            )
            page.get_by_role("button", name="Remove", exact=True).click()
            expect(
                page.get_by_text("Every website currently requires approval.")
            ).to_be_visible()
            field.fill("https://example.com/path")
            page.get_by_role("button", name="Add website").click()
            expect(page.locator("#dialog-error")).to_contain_text(
                "Enter just the website"
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("width", [390, 1280])
def test_mac_permissions_prompt_only_on_explicit_request(
    system, monkeypatch, width
):
    state = system.studio.bot.status()
    monkeypatch.setattr(
        system.studio.bot,
        "status",
        lambda: {
            **state,
            "browser_plugin": True,
            "computer_plugin": True,
            "workspace": "",
        },
    )
    calls = []
    grants = {"accessibility": True, "screen": False}

    def simulate(action, pane):
        calls.append((action, pane))
        return {"opened": True} if action == "settings" else grants

    monkeypatch.setattr(work_access, "mac_permission", simulate)
    with sync_playwright() as pw:
        browser = pw.webkit.launch()
        try:
            page = browser.new_page(viewport=dict(width=width, height=860))
            page.goto(system.studio.launch_url())
            page.get_by_role(
                "button", name="Work permissions", exact=True
            ).click()
            panel = page.locator("#mac-permissions")
            row = panel.locator('[data-permission="screen"]')
            expect(row.get_by_role("status")).to_have_text("Not allowed")
            assert calls and all(action == "status" for action, _ in calls)
            assert page.locator("#dialog").evaluate(
                "el => el.scrollWidth <= el.clientWidth"
            )
            page.get_by_role("button", name="Ask first").click()
            page.get_by_label("Website", exact=True).fill("example.org")
            row.get_by_role("button", name="Request Screen Recording").click()
            expect(panel).to_contain_text("If macOS did not show a prompt")
            row.get_by_role(
                "button", name="Open Screen Recording settings"
            ).click()
            expect(panel).to_contain_text("then return to Work")
            grants["screen"] = True
            page.evaluate("window.dispatchEvent(new Event('focus'))")
            expect(row.get_by_role("status")).to_have_text("Allowed")
            expect(page.get_by_label("Website", exact=True)).to_have_value(
                "example.org"
            )
            assert [c for c in calls if c[0] != "status"] == [
                ("request", "screen"),
                ("settings", "screen"),
            ]
        finally:
            browser.close()


@pytest.mark.browser
def test_work_website_review_is_scoped_to_a_denied_turn():
    theme = Path(__file__).parents[1] / "src/evoninfer/static/harness-theme.js"
    with sync_playwright() as pw:
        browser = pw.webkit.launch()
        try:
            page = browser.new_page()
            page.set_content("""<div data-chat-flow-kind="assistant-step" data-chat-turn="1">
              <p>Error: The site was not approved.</p>
              <p id="leak"></p>
              <pre><code id="code"></code></pre>
            </div>
            <div data-chat-flow-kind="assistant-step" data-chat-turn="2"><p id="normal"></p></div>
            <div data-chat-flow-kind="assistant-step" data-chat-turn="3"><p id="current"></p></div>""")
            page.add_script_tag(path=theme)
            page.evaluate("""() => {
              const call = '<tool_call> <function=browser_open> <parameter=url> https://news.example.org/a?private=1 </parameter> </function> </tool_call>';
              for (const id of ['leak','code','normal']) document.getElementById(id).textContent = call;
              window.addEventListener('message', e => { window.suggestion = e.data; });
              document.getElementById('current').textContent = 'Website access declined for https://news.example.org. I stopped before making this request.';
            }""")
            expect(page.locator("#leak")).not_to_contain_text("<tool_call>")
            for selector in ("#normal", "#code"):
                expect(page.locator(selector)).to_contain_text("<tool_call>")
            for selector in ("#leak", "#current"):
                page.evaluate("window.suggestion = null")
                page.locator(selector).get_by_role(
                    "button", name="Review website"
                ).click()
                page.wait_for_function("window.suggestion !== null")
                assert page.evaluate("window.suggestion") == {
                    "type": "evonwork-show-permissions",
                    "site": "https://news.example.org",
                }
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize(
    ("engine", "width"), [("chromium", 1280), ("webkit", 390)]
)
def test_start_failure_is_actionable_without_sending_data(
    system, monkeypatch, engine, width
):
    from evoninfer import setup_runtime, startup

    system.store.set("local_endpoint", system.url)

    def offline(*args, **kwargs):
        raise ConnectionError("private endpoint")

    monkeypatch.setattr(system.studio.connection, "request", offline)
    monkeypatch.setattr(
        startup.hardware,
        "identity",
        lambda: dict(
            chip="Apple M3 Pro",
            arch="arm64",
            os="macOS 26.1",
            ram_bytes=32 << 30,
            gpu_cores=None,
        ),
    )
    monkeypatch.setattr(
        setup_runtime,
        "installation",
        lambda: dict(
            available=True,
            gguf_available=True,
            sparse_rows=True,
            minimum="15.0",
            dependencies=False,
        ),
    )
    monkeypatch.setattr(setup_runtime, "occupied", lambda port: False)
    with sync_playwright() as pw:
        browser = (
            pw.webkit.launch()
            if engine == "webkit"
            else pw.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_PATH")
                or (CHROME if Path(CHROME).is_file() else None)
            )
        )
        page = browser.new_page(viewport={"width": width, "height": 850})
        external = []
        page.on(
            "request",
            lambda req: (
                external.append(req.url)
                if req.url.startswith("https://")
                else None
            ),
        )
        page.add_init_script(
            "Object.defineProperty(navigator,'clipboard',{value:{writeText:async t=>window.copied=t}})"
        )

        def activate(locator):
            if engine == "webkit":
                locator.press("Enter", timeout=5000)
            else:
                locator.click(timeout=5000)

        try:
            page.goto(system.studio.launch_url())
            activate(page.get_by_role("button", name="Server", exact=True))
            activate(page.get_by_role("button", name="Start engine"))
            box = page.get_by_role("region", name="Server startup")
            expect(box).to_contain_text("EVON-SRV-001")
            expect(box).to_contain_text("Prepare and start")
            activate(box.get_by_text("Report issue…"))
            expect(box.locator("a")).to_have_attribute(
                "href", startup.ISSUE_URL
            )
            activate(box.get_by_text("Copy diagnostic"))
            report = page.evaluate("window.copied")
            assert report == box.locator("pre").text_content()
            assert "32 GiB RAM" in report and "EVON-SRV-001" in report
            assert system.key not in report and system.url not in report
            assert not external
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth"
            )
            activate(box.get_by_text("Dismiss"))
            expect(box).to_be_hidden()
            page.reload()
            expect(box).to_contain_text("EVON-SRV-001")
            system.store.set(
                "setup_last_ready",
                {
                    "choice": dict(
                        variant="GGUF UD-IQ2_XXS", intent="serve", draft=False
                    )
                },
            )
            activate(page.get_by_role("button", name="Start engine"))
            expect(box).to_contain_text("EVON-SRV-006")
            activate(box.get_by_text("Report issue…"))
            expect(box.locator("pre")).to_contain_text("24 GiB budget")
            expect(box.locator("pre")).to_contain_text("GGUF UD-IQ2_XXS")
            assert not external
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("width", [1280, 390])
def test_iq1_channel_switch_is_explicit(system, width, monkeypatch):
    from evoninfer import setup_plan, setup_runtime

    monkeypatch.setattr(
        setup_plan.hardware,
        "identity",
        lambda: dict(
            arch="arm64",
            os="macOS 26.6.2",
            chip="Apple M1 Max",
            gpu_cores=32,
            ram_bytes=64 << 30,
        ),
    )
    monkeypatch.setattr(
        setup_runtime,
        "installation",
        lambda: dict(
            available=True,
            gguf_available=True,
            sparse_rows=True,
            reader_features=dict(compact=True, prefill=True, feedback=True),
            minimum="15.0",
            dependencies=False,
        ),
    )
    monkeypatch.setattr(setup_runtime, "occupied", lambda port: False)
    monkeypatch.setattr(setup_plan.memory, "pressure", lambda: 1)
    system.store.set("local_endpoint", system.url)
    with sync_playwright() as p:
        executable = os.environ.get("CHROMIUM_PATH") or (
            CHROME if Path(CHROME).is_file() else p.chromium.executable_path
        )
        if not Path(executable).is_file():
            pytest.skip("Install Chromium with playwright install chromium")
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(viewport={"width": width, "height": 880})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(system.studio.launch_url())
        page.get_by_role("button", name="Server", exact=True).click()
        if width < 760:
            page.get_by_role("button", name="Toggle navigation").click()
        page.get_by_role("button", name="Model setup", exact=True).click()
        action = page.get_by_label("Setup action")
        action.select_option("serve")
        package = page.get_by_label("Weight package")
        expect(package).to_have_value("MLX Q4")
        scene = page.get_by_role("button", name="Read a codebase")
        scene.click()
        expect(page.locator(".scene-result")).to_contain_text("50.59")
        model = page.get_by_role("combobox", name="Model", exact=True)
        expect(model).to_have_value("qwen4-35b-a3b")
        expect(model.locator("option")).to_have_count(1)
        assert page.evaluate("""() => {
          const nodes = document.querySelectorAll('.setup-scenes, select[name=model], select[name=variant]');
          return nodes.length === 3 && nodes[0].classList.contains('setup-scenes')
            && nodes[1].name === 'model' && nodes[2].name === 'variant';
        }""")
        option = package.locator("option", has_text="MemoryLake-Agent-IQ1")
        expect(option).to_contain_text("20.16 GiB")
        with page.expect_request("**/api/setup/review") as req:
            package.select_option(label=option.inner_text())
        choice = req.value.post_data_json
        assert choice["variant"] == "GGUF UD-IQ1_S"
        assert choice["weight_release"] == "iq1-research-v1"
        assert choice["workload"] == "repo" and choice["kernel"] == "cold-32k"
        assert choice["context"] == 32768 and not choice["draft"]
        expect(scene).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".scene-result")).to_have_count(0)
        expect(page.locator(".setup-readiness")).not_to_contain_text("22/25")
        expect(
            page.locator("option[value=cpu],option[value=recirculation]")
        ).to_have_count(0)
        expect(
            page.get_by_label("Include DFlash2 draft weights")
        ).to_be_disabled()
        expect(
            page.get_by_role("button", name="Review configuration")
        ).to_be_enabled()
        if folder := os.environ.get("EVON_VISUAL_EVIDENCE"):
            Path(folder).mkdir(parents=True, exist_ok=True)
            page.locator(".setup-selection").screenshot(
                path=Path(folder) / f"weights-{width}.png"
            )
        page.get_by_role("button", name="Everyday work").click()
        expect(page.get_by_label("Context window (tokens)")).to_have_value(
            "16384"
        )
        action.select_option("download")
        expect(package).to_have_value("release:iq1-research-v1")
        page.get_by_label("Download connections").select_option("7")
        expect(package).to_have_value("release:iq1-research-v1")
        expect(
            page.get_by_text("IQ1_S expert refit", exact=False)
        ).to_be_visible()
        expect(
            page.get_by_role("button", name="Enable daily checks")
        ).to_be_visible()
        assert page.locator(".weight-channel").evaluate(
            "(el) => el.scrollWidth <= el.clientWidth+1"
        )
        page.get_by_role("button", name="Review configuration").click()
        expect(
            page.get_by_text("GitHub fallback", exact=False)
        ).to_contain_text("MemoryLake-Agent-IQ1")
        page.get_by_role("button", name="Back to choices").click()
        with page.expect_request("**/api/setup/review") as req:
            package.select_option("GGUF UD-IQ1_S")
        assert "weight_release" not in req.value.post_data_json
        expect(package).to_have_value("GGUF UD-IQ1_S")
        expect(page.locator(".setup-selected")).to_have_count(1)
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth"
        )
        assert not system.store.setting("setup_last_ready", None)
        assert not errors
        browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("engine,width", [("chromium", 1280), ("webkit", 390)])
def test_guided_profiles(system, monkeypatch, engine, width):
    from test_console_layout import capture, launch, open_page
    from test_profiles import local_mac

    owner = local_mac(system, monkeypatch)
    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": width, "height": 850}, color_scheme="dark"
        )
        page.set_default_timeout(5500)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def click(name):
            page.get_by_role("button", name=name, exact=True).click()

        def check(stage):
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth && [...document.querySelectorAll('.profiles, .profile-list, .profile-facts, .profile-line')].every(e => e.scrollWidth <= e.clientWidth + 1)"
            )
            capture(page, f"profiles-{stage}-{width}")

        try:
            open_page(page, system, "profiles", width)
            click("Get started")
            expect(
                page.locator('[data-action="profile-scene"][data-id="agent"]')
            ).to_have_attribute("aria-pressed", "true")
            check("scene")
            click("Next")
            expect(page.get_by_label("Profile name")).to_have_value(
                "Everyday work"
            )
            check("hardware")
            click("Next")
            expect(
                page.get_by_role("heading", name="Review your profile")
            ).to_be_visible()
            check("review")
            click("Save profile")
            click("New profile")
            page.locator(
                '[data-action="profile-scene"][data-id="light"]'
            ).click()
            click("Next")
            page.get_by_text("Change model or weights").click()
            package = page.get_by_label("Weight package")
            option = package.locator("option").filter(
                has_text="MemoryLake-Agent-IQ1"
            )
            package.select_option(option.get_attribute("value"))
            expect(page.locator(".profile-facts").first).to_contain_text(
                "MemoryLake-Agent-IQ1"
            )
            check("light")
            click("Next")
            click("Save profile")
            click("Compare")
            items = owner.library.snapshot()["items"]
            assert len(items) == 2
            assert items[1]["choice"]["total_mib"] == 12288
            assert items[1]["choice"]["weight_release"] == "iq1-research-v1"
            expect(
                page.get_by_role("heading", name="Compare profiles")
            ).to_be_visible()
            check("compare")
            click("All profiles")
            check("list")
            page.get_by_role("button", name="Delete", exact=True).last.click()
            click("Delete profile")
            expect(page.locator(".profile-list article")).to_have_count(1)
            assert owner.status() is None
            assert not errors
        finally:
            browser.close()


@pytest.mark.browser
def test_server_explains_live_and_unknown_measurements(system, monkeypatch):
    from test_console_layout import capture, launch, open_page
    from test_profiles import local_mac

    local_mac(system, monkeypatch)
    with sync_playwright() as pw:
        browser = launch(pw, "chromium")
        page = browser.new_page(
            viewport={"width": 1280, "height": 850}, color_scheme="dark"
        )
        page.set_default_timeout(6000)
        try:
            open_page(page, system, "overview", 1280)
            health = page.get_by_role("region", name="Server health")
            expect(health).to_contain_text("No reading")
            expect(health).to_contain_text("Run a self-check")
            health.get_by_text("How requests run").click()
            expect(health.get_by_text("Read input")).to_be_visible()

            def diagnostics(route):
                res = route.fetch()
                data = res.json()
                data.update(
                    engine_profile=dict(slots=4, dflash=True),
                    memory_guard=dict(
                        accounted_bytes=9 << 30, limit_bytes=12 << 30
                    ),
                    native=dict(
                        prefix_storage_bytes=1 << 30,
                        prefix_budget_bytes=2 << 30,
                    ),
                )
                route.fulfill(response=res, json=data)

            queue = 3

            def usage(route):
                res = route.fetch()
                data = res.json()
                data.update(queued=queue, generating=4, open_connections=8)
                route.fulfill(response=res, json=data)

            page.route("**/api/diagnostics", diagnostics)
            page.route("**/api/local-server", usage)
            page.reload()
            expect(health).to_contain_text("Requests are waiting")
            health.get_by_text("How requests run").click()
            expect(health).to_contain_text("DFlash2 proposes tokens")
            expect(health).to_contain_text("Peak queue · 3 waiting")
            expect(
                health.get_by_role("progressbar", name="In progress")
            ).to_have_attribute("max", "4")
            expect(
                health.get_by_role("progressbar", name="Engine memory")
            ).to_have_attribute("value", str(9 << 30))
            expect(
                health.get_by_role("progressbar", name="Prefix cache")
            ).to_have_attribute("value", str(1 << 30))
            active = health.get_by_role("button", name="Active clients")
            expect(active).to_be_visible()
            capture(page, "profiles-health-1280")
            queue = 0
            expect(active).to_have_count(0, timeout=9500)
            expect(health.get_by_text("Read input")).to_be_visible()
            expect(health).to_contain_text("Peak queue · 3 waiting")
            page.set_viewport_size({"width": 390, "height": 850})
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth"
            )
            health.get_by_role("button", name="Usage by key").click()
            expect(
                page.locator('#sidebar [data-page="usage"]')
            ).to_have_attribute("aria-current", "page")
        finally:
            browser.close()


@pytest.mark.browser
def test_download_is_visible_and_never_autoswitches(
    system, monkeypatch, mirror_fixture
):
    from test_console_layout import capture, launch, open_page
    from test_model_transfer import SPAN
    from test_profiles import local_mac, request

    owner = local_mac(system, monkeypatch)
    mirror_fixture.delay = 0.045
    mirror_fixture.add("GGUF UD-IQ1_S", [15 * SPAN, 13 * SPAN])
    choice = dict(
        intent="serve",
        variant="GGUF UD-IQ1_S",
        total_mib=12288,
        download_workers=3,
    )
    with sync_playwright() as pw:
        browser = launch(pw, "chromium")
        page = browser.new_page(
            viewport={"width": 1280, "height": 850}, color_scheme="dark"
        )
        page.set_default_timeout(12000)
        try:
            page.add_init_script(
                "window.notices=[];window.webkit={messageHandlers:{evonFilesReady:{postMessage:id=>window.notices.push(id)}}}"
            )
            owner.library.command(request(owner, choice, action="prepare"))
            open_page(page, system, "profiles", 1280)
            progress = page.get_by_role("region", name="File progress")
            expect(progress.locator("li")).to_have_count(2)
            expect(progress).to_contain_text("/s")
            expect(progress).to_contain_text("3 / 3")
            expect(progress).to_contain_text("sec")
            progress.scroll_into_view_if_needed()
            capture(page, "profiles-download-1280")
            page.get_by_role("button", name="Pause", exact=True).click()
            resume = page.get_by_role("button", name="Resume", exact=True)
            expect(resume).to_be_visible()
            assert owner.connection.request("/v1/models")["data"]
            mirror_fixture.delay = 0.001
            resume.click()
            expect(progress).to_contain_text("2 of 2 verified")
            page.wait_for_function("window.notices.length===1")
            assert owner.status() is None
            assert not system.store.setting("setup_last_ready", None)
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("engine,width", [("chromium", 1280), ("webkit", 390)])
def test_server_memory_explains_blocked_and_recovered(
    system, monkeypatch, engine, width
):
    from test_console_layout import capture, launch, open_page
    from test_profiles import local_mac

    local_mac(system, monkeypatch, ram=16)
    gib = 1 << 30
    guard = dict(
        blocked=True,
        accounted_bytes=1 * gib,
        limit_bytes=12 * gib,
        peak_bytes=13 * gib,
        last_unload="memory_budget",
        last_budget_check=dict(
            phase="cold", measured_bytes=2 * gib, startup_bytes=11 * gib
        ),
    )
    state = dict(
        hardware=dict(
            ram_bytes=16 * gib, pressure="Normal", chip="Apple M2 Max"
        ),
        memory_guard=guard,
        native={},
        worker_pid=None,
        verified_report_id="existing-report",
    )

    def diagnostics(route):
        res = route.fetch()
        route.fulfill(response=res, json={**res.json(), **state})

    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": width, "height": 920},
            color_scheme="dark" if width > 760 else "light",
        )
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/api/diagnostics", diagnostics)
        try:
            open_page(page, system, "overview", width)
            health = page.get_by_role("region", name="Server health")
            expect(health).to_contain_text("Requests blocked")
            expect(health).not_to_contain_text("Ready for requests")
            badge = page.locator("#topbar .status-label")
            expect(badge).to_have_text("Requests blocked")
            health.get_by_role("button", name="Memory details").click()
            guide = page.get_by_role("region", name="Memory and cache guide")
            expect(guide).to_contain_text("1 GiB over limit")
            expect(guide).to_contain_text("13 GiB / 12 GiB")
            expect(guide).to_contain_text("12 GiB / 16 GiB")
            guide.locator("summary").click()
            expect(guide).to_contain_text("No reading")
            expect(guide.get_by_role("progressbar")).to_have_count(3)
            capture(page, f"memory-blocked-{width}")
            guard["blocked"] = False
            refresh = page.get_by_role("button", name="Refresh", exact=True)
            refresh.click()
            expect(guide).to_contain_text("Model could not fit")
            expect(badge).to_have_text("Check memory")
            state.update(
                worker_pid=123,
                native=dict(
                    prefix_disk_limit=0,
                    kv_valid_bytes=gib,
                    kv_allocated_bytes=4 * gib,
                    prefix_storage_bytes=0,
                    prefix_budget_bytes=2 * gib,
                ),
            )
            guard.update(
                blocked=False,
                peak_bytes=10 * gib,
                accounted_bytes=9 * gib,
                last_budget_check=dict(
                    phase="resident", measured_bytes=9 * gib, startup_bytes=0
                ),
            )
            refresh.click()
            expect(badge).to_have_text("Server online")
            expect(guide).to_contain_text("3 GiB below the engine limit")
            expect(guide).not_to_contain_text("over limit")
            expect(guide).to_contain_text("Last running check")
            expect(guide).to_contain_text("Disabled")
            expect(guide.get_by_role("progressbar")).to_have_count(5)
            expect(
                guide.get_by_role("progressbar", name="Hot prefix cache")
            ).to_have_attribute("value", "0")
            expect(guide.get_by_text("Conversation state")).to_be_visible()
            expect(page.locator("#toast")).to_be_empty(timeout=6500)
            capture(page, f"memory-live-{width}")
            assert page.evaluate(
                "document.documentElement.scrollWidth<=innerWidth"
            )
            assert guide.evaluate(
                "el => [el,...el.querySelectorAll('.server-capacity,.profile-line')].every(x=>x.scrollWidth<=x.clientWidth+1)"
            )
            guide.locator("summary").focus()
            state["hardware"]["pressure"] = "Critical"
            guard.update(
                accounted_bytes=None, last_budget_check={"phase": "cold"}
            )
            expect(guide).to_contain_text(
                "Critical memory pressure", timeout=9500
            )
            expect(guide.locator("summary")).to_be_focused()
            expect(badge).to_have_text("Check memory")
            expect(guide.locator(".budget-check")).to_have_count(0)
            expect(guide).not_to_contain_text("below the engine limit")
            state.update(external=True)
            refresh.click()
            expect(guide).to_have_count(0)
            assert not errors
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize("engine,width", [("webkit", 390), ("chromium", 1280)])
def test_live_connection_breakdown_and_recovery(
    system, monkeypatch, engine, width
):
    from test_console_layout import capture, launch, open_page
    from test_profiles import local_mac

    local_mac(system, monkeypatch)
    reading = dict(open_connections=8, generating=4, queued=3)

    def summary(route):
        if reading is None:
            route.fulfill(status=503, json={"error": "unavailable"})
            return
        reply = route.fetch()
        route.fulfill(response=reply, json={**reply.json(), **reading})

    def diagnostics(route):
        reply = route.fetch()
        route.fulfill(
            response=reply,
            json={**reply.json(), "engine_profile": {"slots": 4}},
        )

    with sync_playwright() as pw:
        browser = launch(pw, engine)
        page = browser.new_page(
            viewport={"width": width, "height": 920},
            color_scheme="dark" if width > 760 else "light",
        )
        page.set_default_timeout(7000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/api/local-server", summary)
        page.route("**/api/diagnostics", diagnostics)
        try:
            open_page(page, system, "overview", width)
            health = page.get_by_role("region", name="Server health")
            health.locator("summary").click()
            chart = health.locator(".connection-map")
            expect(chart).to_contain_text("All configured slots are busy")
            expect(chart.get_by_role("img")).to_have_attribute(
                "aria-label", "In progress 4, Waiting 3, Other 1"
            )
            assert chart.locator("rect").evaluate_all(
                "nodes=>nodes.map(r=>[r.getAttribute('x'),r.getAttribute('width')])"
            ) == [["0", "4"], ["4", "3"], ["7", "1"]]
            chart.evaluate("n=>n.scrollIntoView({block:'center'})")
            capture(page, f"connection-map-{width}")
            assert chart.evaluate(
                "n=>n.scrollWidth<=n.clientWidth+1 && document.documentElement.scrollWidth<=innerWidth"
            )
            reading = {"runtime_id": "old", "open_connections": 999}
            expect(health).to_contain_text(
                "matched to this engine", timeout=10500
            )
            expect(health.locator("svg[role=img]")).to_have_count(0)
            expect(page.locator("#server-quick")).not_to_contain_text("999")
            again = health.get_by_role("button", name="Check again")
            reading = None
            again.click()
            expect(health).to_contain_text("activity summary did not")
            reading = dict(open_connections=2, generating=2, queued=1)
            again.click()
            expect(health).to_contain_text("missing or inconsistent")
            reading = dict(open_connections=0, generating=0, queued=0)
            again.click()
            expect(health.locator("summary")).to_be_visible()
            health.locator("summary").click()
            expect(chart).to_contain_text("No connections at this reading")
            expect(chart).to_contain_text("Queue seen in 0 of")
            expect(chart.get_by_role("img")).to_have_count(0)
            health.get_by_role("button", name="Watch live requests").click()
            expect(
                page.locator('[data-action="trace-mode"][data-id="live"]')
            ).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#live-requests")).to_be_visible()
            assert not errors
        finally:
            browser.close()


@pytest.mark.browser
def test_overview_drops_stale_readings_when_diagnostics_fail(
    system, monkeypatch
):
    from test_console_layout import launch, open_page
    from test_profiles import local_mac

    local_mac(system, monkeypatch)
    with sync_playwright() as pw:
        browser = launch(pw, "chromium")
        page = browser.new_page(viewport={"width": 1280, "height": 850})
        page.set_default_timeout(8000)
        try:
            open_page(page, system, "overview", 1280)
            health = page.get_by_role("region", name="Server health")
            expect(health.locator(".load-history")).to_be_visible()
            page.route(
                "**/api/diagnostics",
                lambda route: route.fulfill(
                    status=503, json={"error": "unavailable"}
                ),
            )
            expect(health).to_contain_text("Unable to refresh", timeout=10500)
            expect(health.locator(".load-history")).to_have_count(0)
            expect(page.locator("#topbar .status-label")).to_have_text(
                "Status unknown"
            )
            expect(page.locator("#server-quick")).to_have_count(0)
            expect(page.locator("#topbar .engine-control")).to_have_count(0)
            page.unroute("**/api/diagnostics")
            health.get_by_role("button", name="Check again").focus()
            expect(health.locator(".load-history")).to_be_visible(timeout=10500)
            expect(page.locator("#topbar .status-label")).to_have_text(
                "Server online"
            )
        finally:
            browser.close()
