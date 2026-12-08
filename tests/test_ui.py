"""Exercise the same browser assets served by the native client."""

import os
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


@pytest.mark.browser
@pytest.mark.parametrize("viewport", [(1360, 900), (390, 844)])
def test_studio_workflow(system, viewport):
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
        page.get_by_role("heading", name="Workspace overview").wait_for()
        assert "ticket=" not in page.url
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth"
        )

        def go(name):
            if viewport[0] < 760:
                page.get_by_role("button", name="Toggle navigation").click()
            page.locator("#sidebar").get_by_role(
                "button", name=name, exact=True
            ).click()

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
        page.get_by_role("button", name="Start evaluation").click()
        page.get_by_role("heading", name="Browser suite").wait_for()
        page.get_by_role("button", name="Refresh result").click()
        page.get_by_text("1 / 1", exact=True).first.wait_for()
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
        assert not errors
        browser.close()
