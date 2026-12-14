"""Follow the shared desktop and browser wizard with keyboard-accessible controls."""

import os
from pathlib import Path

import pytest
from playwright.sync_api import expect, sync_playwright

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
        page.get_by_role("heading", name="Playground", exact=True).wait_for()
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
        page.get_by_text("Compare all 12 weight packages").click()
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
            page.get_by_role("button", name="Review configuration").click()
            expect(
                page.get_by_text("19.81 GiB", exact=True).first
            ).to_be_visible()
            page.get_by_role("button", name="Back to choices").click()
            page.get_by_label("Engine budget (MiB)").fill("11264")
            page.get_by_label("Engine budget (MiB)").press("Tab")
            expect(status).to_contain_text("Cannot start this configuration")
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
            field = page.get_by_label("Website", exact=True)
            field.fill("example.com")
            page.get_by_role("button", name="Add website").click()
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
