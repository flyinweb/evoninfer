"""Public Mac performance claims, navigation and screenshot controls."""

import functools
import json
import threading
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "website/public"
PAGE = (PUBLIC / "index.html").read_text(encoding="utf-8")


def evidence(name):
    return json.loads((ROOT / "docs/evidence" / f"{name}.json").read_text())


class Inventory(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.bars = {}
        self.panel = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if identifier := values.get("id"):
            assert identifier not in self.ids
            self.ids.add(identifier)
        if tag == "article":
            self.panel = values.get("id")
        if tag == "meter":
            self.bars.setdefault(self.panel, []).append(values["value"])
        for attr in ("src", "href", "srcset"):
            if values.get(attr):
                self.links.append(values[attr])

    def handle_endtag(self, tag):
        if tag == "article":
            self.panel = None


def test_site_links_and_mac_measurements():
    page = Inventory()
    page.feed(PAGE)
    for link in page.links:
        url = urlsplit(link)
        if link.startswith("#"):
            assert url.fragment in page.ids, link
        elif not url.netloc:
            assert (PUBLIC / url.path.lstrip("/")).is_file(), link
        elif (
            url.netloc == "github.com"
            and "/flyinweb/evoninfer/blob/main/" in url.path
        ):
            assert (ROOT / url.path.split("/blob/main/")[1]).is_file(), link
    assert 'content="https://evonwork.vercel.app/assets/social.jpg"' in PAGE
    assert (PUBLIC / "assets/social.jpg").is_file()
    release = evidence("production-agents-repeat")["combined"]
    first = evidence("production-agents")["combined"]
    assert page.bars["concurrent"] == [
        f"{release['installed_correct_per_minute']:.2f}",
        f"{first['installed_correct_per_minute']:.2f}",
        f"{release['stock_correct_per_minute']:.2f}",
    ]
    assert (
        f"{release['installed_correct_per_minute'] / release['stock_correct_per_minute']:.2f}<span>×"
        in PAGE
    )
    assert release["installed_passed"] == first["installed_passed"] == 32
    assert release["stock_passed"] == first["stock_passed"] == 25
    metal = evidence("qwen4-m2max")
    assert page.bars["single"] == [
        f"{metal['initial_totals'][arm]['single']['correct_jobs_per_minute']:.2f}"
        for arm in ("default", "embedded")
    ]
    assert page.bars["metal"] == [
        f"{metal['four_client_mode_0_pooled'][arm]['all_seeds']['correct_jobs_per_minute']:.2f}"
        for arm in ("embedded", "default")
    ]
    warm, cold = evidence("live-sdk-prefix")["cross_conversation_prefix"][
        "calls"
    ][1:]
    assert page.bars["prefix"] == [
        f"{entry['prefill_s']:.3f}" for entry in (warm, cold)
    ]
    assert (
        warm["hit"] == 6144
        and cold["hit"] == 0
        and warm["answer"] == cold["answer"]
    )
    records = [
        evidence(n) for n in ("long-agent-short-root", "long-agent-grid")
    ]
    assert page.bars["long-session"] == [
        f"{60 * run['passed'] / sum(t['elapsed_s'] for t in run['trials']):.2f}"
        for run in records
    ]
    energy = evidence("energy-agents")["trials"][0]
    assert page.bars["energy"] == [
        f"{energy[arm]['energy']['cpu_gpu_j_per_correct_job']:.2f}"
        for arm in ("fused", "stock")
    ]


@pytest.fixture
def website():
    handler = functools.partial(SimpleHTTPRequestHandler, directory=PUBLIC)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.browser
def test_mac_website_controls_and_compact_window(website):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(website + "/#prefix")
            assert (
                page.get_by_role("tab", name="Shared prefix").get_attribute(
                    "aria-selected"
                )
                == "true"
            )
            assert page.locator("#prefix").is_visible()
            page.get_by_role("tab", name="Shared prefix").focus()
            page.keyboard.press("End")
            assert page.locator("#energy").is_visible()
            page.get_by_role("tab", name="Request traces").click()
            capture = page.locator("#workspace-trace [data-expand]")
            capture.click()
            assert page.get_by_role("dialog").is_visible()
            page.get_by_role("button", name="Actual size").click()
            assert (
                page.get_by_role("button", name="Fit to window").get_attribute(
                    "aria-pressed"
                )
                == "true"
            )
            page.keyboard.press("Escape")
            assert not page.get_by_role("dialog").is_visible()
            assert capture.evaluate("e => e === document.activeElement")
            page.set_viewport_size({"width": 430, "height": 830})
            page.get_by_role("button", name="Open navigation").click()
            page.get_by_role("navigation").get_by_role(
                "link", name="Compare"
            ).click()
            assert page.url.endswith("#compare")
            assert not page.get_by_role("navigation").is_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth === innerWidth"
            )
            assert not errors
        finally:
            browser.close()
