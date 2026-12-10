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
        page.get_by_role("button", name="EvonInfer", exact=True).click()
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
            page.get_by_role("cell", name="Numerical reference · download")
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
