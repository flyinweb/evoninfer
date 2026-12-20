"""Public Mac performance claims, navigation and screenshot controls."""

import functools
import json
import sys
import threading
from datetime import datetime
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_evidence  # noqa: E402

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
        self.row = None
        self.rows = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if identifier := values.get("id"):
            assert identifier not in self.ids
            self.ids.add(identifier)
        if tag == "tr" and (arm := values.get("data-arm")):
            self.row = arm
            self.rows[arm] = []
        if tag == "article":
            self.panel = values.get("id")
        if tag == "meter":
            self.bars.setdefault(self.panel, []).append(values["value"])
        for attr in ("src", "href", "srcset"):
            if values.get(attr):
                self.links.append(values[attr])

    def handle_data(self, data):
        if self.row and data.strip():
            self.rows[self.row].append(data.strip())

    def handle_endtag(self, tag):
        if tag == "tr":
            self.row = None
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
            asset = PUBLIC / url.path.lstrip("/")
            if url.path.endswith("/"):
                asset /= "index.html"
            assert asset.is_file(), link
        elif (
            url.netloc == "github.com"
            and "/flyinweb/evoninfer/blob/main/" in url.path
        ):
            assert (ROOT / url.path.split("/blob/main/")[1]).is_file(), link
    share_image = "assets/evonwork-local-and-shared.jpg"
    assert (
        f'content="https://evonwork.vercel.app/{share_image}?v=tailnet"' in PAGE
    )
    assert (PUBLIC / share_image).is_file()
    markup = " ".join(PAGE.split())
    hero = markup.split('<section class="hero"', 1)[1].split("</section>", 1)[0]
    heading = hero.split('<h1 id="hero-heading">', 1)[1].split("</h1>", 1)[0]
    assert "100% local." in heading and "100% open source." in hero
    assert "Your own AI." in hero and "At full speed." in hero
    assert "open-source" in page.ids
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
    shipping = site_evidence.values(site_evidence.current_record())
    assert f"<strong>{shipping['peak_rate']}</strong>" in hero
    assert (
        f"{shipping['peak_passed']}/{shipping['peak_total']} recurrent tickets in {shipping['peak_wall']} s"
        in hero
    )
    assert shipping["peak_profile"] in hero and shipping["peak_date"] in hero
    assert "M2 Max best" in hero and "One client" in hero
    assert f"{shipping['peak_decode']} tok/s native decode" in hero
    assert page.bars["single"] == [
        shipping["peak_rate"],
        shipping["embedded_single_rate"],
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
def test_bot_name_preview_and_reference_mac_peak(website):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context()
            page = context.new_page()
            page.goto(website, wait_until="networkidle")
            field = page.get_by_role("textbox", name="Preview your bot name")
            name = page.locator("[data-bot-name]")
            requests = []
            page.on("request", lambda request: requests.append(request.url))
            field.fill("Café & Studio")
            expect(name).to_have_text("Café & Studio")
            assert not requests
            assert not urlsplit(page.url).query
            field.fill("   ")
            expect(name).to_have_text("EvonBot")
            field.fill("Release desk")
            fresh = context.new_page()
            fresh.goto(website)
            expect(fresh.locator("[data-bot-name]")).to_have_text("EvonBot")
            page.locator(".hero-result").click()
            expect(page.locator("#single")).to_be_visible()
            metrics = site_evidence.values(site_evidence.current_record())
            expect(page.locator("#single h3")).to_have_text(
                metrics["peak_rate"]
            )
            expect(page.locator("#single .bar").first).to_contain_text(
                metrics["peak_rate"]
            )
            assert urlsplit(page.url).fragment == "single"
            page.locator('#single a[href="#four-client"]').click()
            expect(page.locator("#mac-runtimes h3")).to_have_text(
                metrics["peak_rate"]
            )
            expect(page.locator("#four-client")).to_be_visible()
            expect(page.locator("#four-client .bar").first).to_contain_text(
                metrics["comparison_rate"]
            )
            page.go_back()
            expect(page.locator("#single")).to_be_visible()
        finally:
            browser.close()


@pytest.mark.browser
def test_mac_website_controls_and_compact_window(website):
    from playwright.sync_api import expect, sync_playwright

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
            expect(page.get_by_role("dialog")).to_be_hidden()
            expect(capture).to_be_focused()
            tools = page.locator("#work-tools")
            expect(tools.locator("[data-expand]")).to_have_count(2)
            for slug in ("browser-use", "computer-use"):
                figure = tools.locator("#" + slug)
                shot = figure.locator("[data-expand]")
                shot.click()
                expect(page.locator("#viewer-title")).to_have_text(
                    figure.locator("h3").inner_text()
                )
                page.keyboard.press("Escape")
                expect(shot).to_be_focused()
            page.goto(website + "/#preview-computer-use")
            page.reload()
            expect(page.get_by_role("dialog")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.get_by_role("dialog")).to_be_hidden()
            page.set_viewport_size({"width": 430, "height": 830})
            page.get_by_role("button", name="Open navigation").click()
            page.get_by_role("navigation", name="Main").get_by_role(
                "link", name="Compare"
            ).click()
            assert page.url.endswith("#compare")
            assert not page.get_by_role("navigation", name="Main").is_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth === innerWidth"
            )
            assert not errors
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize(
    ("engine", "device", "width", "height"),
    [
        ("webkit", "iPhone 13", 390, 844),
        ("chromium", "Pixel 7", 412, 915),
        ("chromium", "iPhone SE", 320, 568),
        ("webkit", "iPhone 13", 844, 390),
    ],
)
def test_mobile_site_touch_history_and_screenshot_size(
    website, engine, device, width, height
):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver:
        browser_type = getattr(driver, engine)
        if (
            engine == "webkit"
            and not Path(browser_type.executable_path).exists()
        ):
            pytest.skip(
                "Install the Playwright WebKit browser for iPhone coverage"
            )
        browser = browser_type.launch()
        try:
            profile = {
                **driver.devices[device],
                "viewport": {"width": width, "height": height},
            }
            page = browser.new_page(**profile)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(website)
            personal = page.get_by_role("tab", name="My MacBook")
            team = page.get_by_role("tab", name="Family & team")
            expect(personal).to_have_attribute("aria-selected", "true")
            expect(page.locator("#my-macbook picture img")).to_be_in_viewport(
                ratio=0.5
            )
            page.get_by_role(
                "link", name="Share one Mac with your family or team."
            ).tap()
            expect(
                page.get_by_role("tabpanel", name="Family & team")
            ).to_be_visible()
            expect(page.locator("#my-macbook")).to_be_hidden()
            expect(team).to_have_attribute("aria-selected", "true")
            assert page.url.endswith("#family-team")
            shared_image = page.locator("#family-team picture img")
            expect(shared_image).to_be_in_viewport(ratio=0.5)
            assert "bot-shared-mac" in shared_image.evaluate(
                "async e => { await e.decode(); return e.currentSrc; }"
            )
            scene = page.locator("#family-team .shared-art")
            for view, word in (
                ("Home", "hike"),
                ("Office", "code review"),
                ("Train", "meeting notes"),
            ):
                radio = scene.get_by_role("radio", name=view, exact=True)
                radio.tap()
                expect(radio).to_be_checked()
                expect(scene).to_have_attribute(
                    "data-network-view", view.lower()
                )
                expect(scene.locator(".network-description")).to_contain_text(
                    word
                )
                assert "bot-shared-mac.webp" in shared_image.evaluate(
                    "async e => { await e.decode(); return e.currentSrc; }"
                )
            scene.get_by_role("radio", name="Network", exact=True).tap()
            expect(scene.locator(".network-hotspots")).to_be_visible()
            scene.locator('.network-hotspots label[for="view-office"]').tap()
            expect(
                scene.get_by_role("radio", name="Office", exact=True)
            ).to_be_checked()
            scene.get_by_role("radio", name="Office", exact=True).focus()
            page.keyboard.press("ArrowLeft")
            expect(
                scene.get_by_role("radio", name="Home", exact=True)
            ).to_be_checked()
            scene.get_by_role("radio", name="Network", exact=True).tap()
            page.reload()
            expect(team).to_have_attribute("aria-selected", "true")
            expect(page.locator("#family-team")).to_contain_text(
                "Mac mini or Mac Studio"
            )
            expect(page.locator("#family-team")).to_contain_text("Tailscale")
            page.get_by_role("link", name="See server usage").tap()
            sharing = page.locator("#workspace-sharing")
            expect(sharing).to_be_visible()
            expect(sharing).to_contain_text("Signed installer")
            capture = sharing.locator("[data-expand]")
            capture.tap()
            url = sharing.locator("img").evaluate("img => img.currentSrc")
            assert url.endswith(
                "/usage-mobile.png" if width <= 640 else "/usage.png"
            )
            expect(page.locator("#viewer-image")).to_have_attribute("src", url)
            page.get_by_role("button", name="Close screenshot").tap()
            expect(capture).to_be_focused()
            page.go_back()
            expect(page).to_have_url(website + "/#family-team")
            expect(team).to_have_attribute("aria-selected", "true")
            team.focus()
            page.keyboard.press("ArrowLeft")
            expect(personal).to_be_focused()
            expect(personal).to_have_attribute("aria-selected", "true")
            page.go_back()
            expect(team).to_have_attribute("aria-selected", "true")
            personal.tap()
            chooser = page.get_by_role("combobox", name="Benchmark workload")
            first_workload = chooser.input_value()
            chooser.select_option("energy")
            page.go_back()
            expect(chooser).to_have_value(first_workload)
            menu = page.get_by_role("button", name="Open navigation")
            assert menu.bounding_box()["height"] >= 44
            menu.tap()
            expect(page.get_by_role("navigation", name="Main")).to_be_visible()
            page.go_back()
            expect(menu).to_be_visible()
            expect(page.get_by_role("navigation", name="Main")).to_be_hidden()
            menu.tap()
            page.get_by_role("navigation", name="Main").get_by_role(
                "link", name="Product", exact=True
            ).tap()
            expect(page.locator("#product-heading")).to_be_focused()
            page.get_by_role("tab", name="Request traces").tap()
            capture = page.locator("#workspace-trace [data-expand]")
            img = capture.locator("img")
            img.scroll_into_view_if_needed()
            size = img.evaluate(
                """async e => {
                    await e.decode();
                    return [e.clientWidth, e.clientHeight, e.naturalWidth, e.naturalHeight];
                }"""
            )
            assert size[2] and abs(size[0] / size[1] - size[2] / size[3]) < 0.02
            capture.tap()
            viewer = page.get_by_role("dialog")
            expect(viewer).to_be_visible()
            expect(page.locator("#viewer-position")).to_have_text("3 of 7")
            page.get_by_role("button", name="Next screenshot").tap()
            expect(page.locator("#viewer-position")).to_have_text("4 of 7")
            page.get_by_role("button", name="Previous screenshot").tap()
            page.get_by_role("button", name="Actual size").tap()
            content = page.locator(".viewer-content")
            assert content.evaluate(
                "e => e.scrollWidth > e.clientWidth && e.scrollHeight > e.clientHeight"
            )
            content.evaluate("e => e.scrollTo(200, 150)")
            assert content.evaluate("e => e.scrollLeft > 0 && e.scrollTop > 0")
            close = page.get_by_role("button", name="Close screenshot")
            box = close.bounding_box()
            assert box["width"] >= 44 and box["height"] >= 44
            assert box["x"] + box["width"] <= width + 1 and box["y"] >= 0
            page.go_back()
            expect(viewer).to_be_hidden()
            expect(capture).to_be_focused()
            expect(page).to_have_url(website + "/#workspace-trace")
            page.go_forward()
            expect(viewer).to_be_visible()
            close.tap()
            expect(viewer).to_be_hidden()
            menu.tap()
            page.get_by_role("navigation", name="Main").get_by_role(
                "link", name="Agent lab"
            ).tap()
            choice = page.get_by_role("combobox", name="Benchmark workload")
            expect(choice).to_be_visible()
            assert choice.bounding_box()["height"] >= 44
            choice.select_option("prefix")
            expect(page.locator("#prefix")).to_be_visible()
            choice.select_option("energy")
            expect(page.locator("#energy")).to_be_visible()
            page.go_back()
            expect(choice).to_have_value("prefix")
            page.reload()
            expect(choice).to_have_value("prefix")
            menu.tap()
            page.get_by_role("navigation", name="Main").get_by_role(
                "link", name="Compare"
            ).tap()
            expect(page.locator("#compare-heading")).to_be_focused()
            if width <= 640:
                expect(page.locator("tr.own .mobile-unit")).to_be_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            compare = page.get_by_role("combobox", name="Compare EvonWork with")
            compare.select_option(label="oMLX")
            expect(page).to_have_url(website + "/#compare-omlx")
            page.reload()
            expect(compare).to_have_value("omlx")
            expect(
                page.locator(".compare-table tbody tr:visible")
            ).to_have_count(2)
            assert (
                "oMLX"
                in page.locator(
                    ".compare-table tbody tr:visible"
                ).last.inner_text()
            )
            compare.select_option("")
            assert page.locator(".compare-table tbody tr:visible").count() > 5
            menu.tap()
            page.get_by_role("navigation", name="Main").get_by_role(
                "link", name="Open source", exact=True
            ).tap()
            expect(page.locator("#source-heading")).to_be_focused()
            expect(
                page.get_by_role("link", name="Explore the source")
            ).to_have_attribute("href", "https://github.com/flyinweb/evoninfer")
            sources = page.locator("#start .model-sources")
            sources.locator("summary").tap()
            expect(sources.locator("a")).to_have_count(4)
            expect(sources.locator("code")).to_be_visible()
            assert sources.evaluate(
                "(box) => box.scrollWidth <= box.clientWidth + 1"
            )
            assert not errors
        finally:
            browser.close()


@pytest.mark.browser
def test_footer_feedback_links_and_private_draft(website):
    from playwright.sync_api import expect, sync_playwright

    chooser = "https://github.com/flyinweb/evoninfer/issues/new/choose"
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context(
                viewport={"width": 320, "height": 568},
                permissions=["clipboard-read", "clipboard-write"],
            )
            page = context.new_page()
            page.goto(website + "/#feedback")
            channels = page.get_by_role("navigation", name="Feedback channels")
            expect(
                channels.get_by_role("link", name="GitHub Issues")
            ).to_have_attribute("href", chooser)
            channels.get_by_role("link", name="Discord feedback").click()
            expect(page).to_have_url(website + "/discord/")
            expect(page.get_by_role("heading", level=1)).to_have_text(
                "Discord feedback"
            )
            expect(
                page.get_by_role("link", name="Open GitHub Issues")
            ).to_have_attribute("href", chooser)
            invite = urlsplit(
                page.get_by_role(
                    "link", name="Join #feedback on Discord"
                ).get_attribute("href")
            )
            assert invite.scheme == "https" and invite.netloc == "discord.gg"
            assert invite.path.strip("/").isalnum()
            draft = page.get_by_label("Your draft")
            text = "Timed out when opening a new workspace."
            requests = []
            page.on("request", lambda r: requests.append(r.url))
            draft.fill(text)
            page.get_by_role("button", name="Copy draft").click()
            expect(page.get_by_role("status")).to_have_text("Draft copied.")
            assert page.evaluate("navigator.clipboard.readText()") == text
            page.evaluate(
                "Object.defineProperty(navigator,'clipboard',{value:undefined})"
            )
            page.get_by_role("button", name="Copy draft").click()
            expect(draft).to_be_focused()
            assert draft.evaluate(
                "e => e.selectionEnd - e.selectionStart"
            ) == len(text)
            assert not requests
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            fresh = context.new_page()
            fresh.goto(website + "/discord/")
            expect(fresh.get_by_label("Your draft")).not_to_have_value(text)
        finally:
            browser.close()


def test_published_mac_runtimes_match_every_case_and_displayed_score():
    report = evidence("macos-agent-peers")
    control = evidence("qualified-agents")
    inputs = {
        (t["seed"], c["index"]): c["input_sha256"]
        for t in control["trials"]
        for c in t["stock"]["cases"]
    }
    page = Inventory()
    page.feed(PAGE)
    arms = report["arms"]
    assert set(arms) >= {"evon", "nano77", "nano75", "omlx", "llama"}
    assert len(inputs) == 32
    current = site_evidence.values(site_evidence.current_record())
    # Reconstruct the latest cached-stock control from exactly the same 32 inputs.
    catalog = site_evidence.load(ROOT / "website/four-client-profiles.json")
    latest = max(
        catalog, key=lambda r: datetime.fromisoformat(r["recorded_at"])
    )
    paired = site_evidence.load(ROOT / "docs/evidence" / latest["file"])
    paired_runs = [
        t for t in paired["trials"] if t["seed"] in report["workload"]["seeds"]
    ]
    for arm in ("fused", "stock"):
        assert {
            (t["seed"], case["index"]): case["input_sha256"]
            for t in paired_runs
            for case in t[arm]["cases"]
        } == inputs
    stock_rows = [t["stock"] for t in paired_runs]
    stock_cases = [c for t in stock_rows for c in t["cases"]]
    stock_rate = (
        60
        * sum(c["passed"] for c in stock_cases)
        / sum(t["wall_s"] for t in stock_rows)
    )
    stock_p95 = sorted(c["wall_s"] for c in stock_cases)[30]
    expected = {
        k: f"{arm['correct_per_minute']:.2f}" for k, arm in arms.items()
    }
    expected.update(
        evon=current["comparison_rate"], nano77cache=f"{stock_rate:.2f}"
    )
    assert page.bars["mac-runtimes"] == [expected[key] for key in page.rows]
    for name, arm in arms.items():
        cases = [c for seed in arm["seeds"] for c in seed["cases"]]
        assert {
            (seed["seed"], c["index"]): c["input_sha256"]
            for seed in arm["seeds"]
            for c in seed["cases"]
        } == inputs
        passed = sum(c["passed"] for c in cases)
        seconds = sum(t["wall_s"] for t in arm["seeds"])
        assert passed == arm["passed"]
        assert arm["correct_per_minute"] == pytest.approx(60 * passed / seconds)
        assert sorted(c["wall_s"] for c in cases)[30] == arm["p95_job_s"]
        assert sum(arm["paired_with_evoninfer"].values()) == len(cases) == 32
        row = " ".join(page.rows[name])
        if name == "evon":
            assert (
                current["comparison_rate"] in row
                and f"P95 {current['comparison_p95']} s" in row
            )
            assert current["comparison_profile"] in row
            continue
        if name == "nano77cache":
            assert (
                f"{stock_rate:.2f}" in row and f"P95 {stock_p95:.2f} s" in row
            )
            continue
        assert f"{arm['correct_per_minute']:.2f}" in row
        assert f"{passed}/32 passed" in row
        assert f"P95 {arm['p95_job_s']:.2f} s" in row
    assert {"nano77cache", "ollama"} <= arms.keys()
    for arm in arms.values():
        counts = [c for seed in arm["seeds"] for c in seed["cases"]]
        assert arm["per_turn"][0]["calls"] == len(counts)
    assert f"<strong>{current['comparison_rate']}</strong" in PAGE


def test_site_labels_the_high_throughput_source_profile_and_its_release_status():
    page = " ".join(PAGE.split())
    timing = evidence("m2max-candidate-96-timing")
    rates = {}
    for arm in ("fused", "stock"):
        runs = [trial[arm] for trial in timing["trials"]]
        outcomes = [case["passed"] for run in runs for case in run["cases"]]
        rates[arm] = 60 * sum(outcomes) / sum(run["wall_s"] for run in runs)
        assert (
            f"completed {sum(outcomes)}/{len(outcomes)} at {rates[arm]:.2f}"
            in page
        )
    gain = 100 * (rates["fused"] / rates["stock"] - 1)
    assert f"The pooled gain was {gain:.1f}%" in page
    assert sum(not row["failures"] for row in timing["cohort_checks"]) == 1
    assert (
        len(timing["cohort_checks"]) == 3
        and not timing["combined"]["qualified"]
    )
    assert "1 of 3 cohorts reached the 40% release threshold" in page
    recurrent = evidence("m2max-candidate-96-quality")["recurrent"]["trials"]
    tps = sum(r["output_tokens"] for r in recurrent) / sum(
        r["elapsed_s"] for r in recurrent
    )
    passed = sum(r["passed"] for r in recurrent)
    total = sum(r["requested_jobs"] for r in recurrent)
    assert (
        f"{passed}/{total} single-client tickets at {tps:.2f} tok/s end to end"
        in page
    )
    assert "Two coding exercises and two multi-turn tool-use cases" in page
    arms = evidence("macos-agent-peers")["arms"]
    for name in ("evon", "nano77cache"):
        first_turn = arms[name]["per_turn"][0]
        cold_starts = len(arms[name]["seeds"])
        warm_calls = first_turn["calls"] - cold_starts
        assert f"{first_turn['cached_tokens'] // warm_calls:,}" in page
        assert f"{first_turn['native_prefill_seconds']:.2f} s" in page


def test_mac_downloads_use_one_versioned_github_release():
    page = Inventory()
    page.feed(PAGE)
    releases = "https://github.com/flyinweb/evoninfer/releases"
    measured = site_evidence.current_record()
    record = site_evidence.current_release(measured)
    tag = record["tag"]
    image = f"{releases}/download/{tag}/{record['image']}"
    assert page.links.count(image) == 3
    assert f"{image}.sha256" in page.links
    assert f"{releases}/tag/{tag}" in page.links
    hero = PAGE.split('class="hero"', 1)[1].split("</section>", 1)[0]
    title = site_evidence.values(measured, record)["title"]
    note = f"""href="{releases}/tag/{tag}">What's new in {title}</a>"""
    assert hero.count(note) == 2
    assert (
        f"https://github.com/flyinweb/evoninfer/blob/{tag}/docs/model-setup.md#review-storage-and-memory"
        in page.links
    )
    setup = " ".join(PAGE.split()).split('id="start"', 1)[1]
    assert "Apple silicon · macOS 15 or later" in setup
    assert "select existing weights" in setup
    assert "Build from source" in setup
    assert "Server → Model setup" in setup
    assert "Download and start" in setup
    assert "Model storage and existing weights" in setup
    assert "~/.evoninfer/models/snapshots/" in setup
    catalog = json.loads(
        (ROOT / "src/evoninfer/data/setup-files.json").read_text()
    )
    for name in ("GGUF UD-IQ1_S", "GGUF UD-IQ2_XXS", "MLX Q4", "DFlash2"):
        spec = catalog[name]
        folder = Path(spec["files"][0]["path"]).parent
        url = f"https://huggingface.co/{spec['repository']}/tree/{spec['revision']}"
        if folder.parts:
            url += f"/{folder.as_posix()}"
        assert f'href="{url}"' in setup


@pytest.mark.browser
@pytest.mark.parametrize(
    ("engine", "width"),
    [("webkit", 390), ("chromium", 320), ("chromium", 801)],
)
def test_local_guides_and_changelog_are_readable_without_javascript(
    website, engine, width
):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver:
        browser = getattr(driver, engine).launch()
        try:
            page = browser.new_page(
                viewport={"width": width, "height": 780},
                java_script_enabled=False,
            )
            page.goto(website)
            if width == 801:
                assert page.locator("#navigation a:visible").evaluate_all(
                    """links => links.every(link => {
                        const text = document.createRange();
                        text.selectNodeContents(link);
                        return text.getClientRects().length === 1;
                    })"""
                )
            page.get_by_role("link", name="All articles", exact=True).click()
            page.get_by_role("navigation", name="Blog categories").get_by_role(
                "link", name="Best practices", exact=True
            ).click()
            expect(page.locator("main header p")).to_contain_text("100% local")
            page.get_by_role(
                "link", name="Bring up an offline Mac from a signed installer"
            ).click()
            expect(page.locator("h1")).to_have_text(
                "Bring up an offline Mac from a signed installer"
            )
            page.get_by_role("navigation", name="On this page").get_by_role(
                "link", name="Prove the agent works while disconnected"
            ).click()
            assert page.url.endswith(
                "#prove-the-agent-works-while-disconnected"
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            page.get_by_role("navigation", name="Main").get_by_role(
                "link", name="Changelog"
            ).click()
            latest = page.locator(".release-row").first
            release_tag = latest.get_attribute("id")
            latest.get_by_role("link", name="Read the deep dive").click()
            expect(page.locator("h1")).to_be_visible()
            page.get_by_role("link", name="View this changelog entry").click()
            assert page.url.endswith("/changelog/#" + release_tag)
            page.goto(
                website
                + "/blog/comparisons/evoninfer-and-cached-nanoattention/"
            )
            expect(
                page.get_by_role("cell", name="44.72", exact=True)
            ).to_be_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
        finally:
            browser.close()


@pytest.mark.browser
@pytest.mark.parametrize(
    ("engine", "width"), [("webkit", 390), ("chromium", 320)]
)
def test_mobile_comparison_figure_sources_and_crawlable_table(
    website, engine, width
):
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as driver:
        browser = getattr(driver, engine).launch()
        try:
            page = browser.new_page(
                viewport={"width": width, "height": 844},
                java_script_enabled=False,
            )
            page.goto(website + "/blog/comparisons/")
            page.get_by_role(
                "navigation", name="Comparison evidence"
            ).get_by_role("link", name="Documented workflows").click()
            page.get_by_role(
                "link", name="LM Studio vs EvonWork on a disconnected Mac"
            ).click()
            figure = page.locator("#evidence")
            expect(figure).to_be_visible()
            expect(figure.locator(".compact-chart")).to_be_visible()
            expect(
                figure.get_by_text("Local document or API answer")
            ).to_be_visible()
            expect(figure.locator("img")).to_be_hidden()
            expect(figure.locator("figcaption a")).to_have_attribute(
                "href", "https://lmstudio.ai/docs/app/offline"
            )
            assert (
                figure.bounding_box()["y"]
                < page.get_by_role(
                    "navigation", name="On this page"
                ).bounding_box()["y"]
            )
            expect(
                page.get_by_role("rowheader", name="LM Studio")
            ).to_be_visible()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )
            figure.get_by_role("link", name="Open full-size figure").click()
            assert page.url.endswith("/assets/figures/offline-desktops.png")
            page.go_back()
            expect(page.locator("h1")).to_contain_text("LM Studio")
            page.goto(
                website + "/blog/comparisons/nanoattention-vs-omlx-on-m2-max/"
            )
            chart = page.locator("#evidence .compact-chart")
            row = chart.get_by_role("listitem").filter(has_text="cache on")
            expect(row).to_contain_text("23.23")
            expect(row).to_contain_text("26/32 passed")
            expect(row.locator("meter")).to_have_attribute("value", "23.23")
            batch = page.locator(".case-tickets").first
            expect(batch.locator("summary")).to_have_text(
                "Inspect the 24 verdicts for seed 1208"
            )
            batch.locator("summary").click()
            expect(batch.get_by_role("table")).to_be_visible()
            expect(batch.locator("tbody tr")).to_have_count(24)
            expect(
                page.get_by_role("link", name="Download the ticket CSV")
            ).to_have_attribute(
                "href", "/benchmarks/comparisons/cache-omlx-dec10.csv"
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            )

            page.set_viewport_size({"width": 1000, "height": 800})
            expect(chart).to_be_hidden()
            image = page.locator("#evidence img")
            expect(image).to_be_visible()
            expect(image).to_have_js_property("naturalWidth", 1280)
        finally:
            browser.close()


@pytest.mark.parametrize(
    "file", ["quality.json", "tools.json", "profiles.json"]
)
def test_mac_matrix_rejects_changed_evidence(file, tmp_path):
    import shutil

    import site_mac_matrix

    folder = tmp_path / "benchmarks/mac-matrix"
    shutil.copytree(PUBLIC / "benchmarks/mac-matrix", folder)
    with (folder / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="unreviewed"):
        site_mac_matrix.render(tmp_path)


def test_mac_matrix_pairs_each_tool_outcome_and_preserves_scope():
    import site_mac_matrix

    index, metrics = site_mac_matrix.evidence(PUBLIC)
    assert len(index["rows"]) == 55
    assert metrics["iq2"]["delta"] == -8
    assert metrics["iq2"]["lost"] == ["24", "120", "152", "160"]
    assert metrics["iq1"]["lost"] == ["24"]
    assert metrics["iq1"]["gained"] == ["0", "40"]
    assert metrics["q4-draft"]["gained"] == ["40"]
    assert metrics["q4"]["passed"] == 21
    assert site_mac_matrix.render(PUBLIC) in PAGE
    assert "single-run source results" in PAGE
    for path in site_mac_matrix.ASSETS:
        assert path in PAGE and (PUBLIC / path.lstrip("/")).is_file()


@pytest.mark.browser
@pytest.mark.parametrize(
    "engine,width", [("chromium", 1320), ("webkit", 390), ("webkit", 320)]
)
def test_mac_picker_matches_every_reviewed_configuration(
    website, engine, width
):
    from playwright.sync_api import sync_playwright

    plans = json.loads(
        (PUBLIC / "benchmarks/mac-matrix/profiles.json").read_bytes()
    )
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        page = browser.new_page(viewport=dict(width=width, height=900))
        page.goto(website + "/#mac-matrix")
        page.locator("#mm-chip").wait_for()
        page.evaluate("document.fonts.ready")
        assert "38-core GPU" in page.inner_text("#mm-status")
        rows = page.locator("#mac-matrix").evaluate("""root => {
          const chip = root.querySelector('#mm-chip');
          const memory = root.querySelector('#mm-memory');
          const results = [];
          for (const option of chip.options) {
            chip.value = option.value;
            chip.dispatchEvent(new Event('change'));
            for (const size of memory.options) {
              memory.value = size.value;
              memory.dispatchEvent(new Event('change'));
              const active = root.querySelectorAll('tr[aria-current="true"]');
              const cols = ['package','cap','context','storage','status'];
              const overflow = [...root.querySelectorAll('label,td,tbody th,strong,p')].some(
                n => n.clientWidth && n.scrollWidth > n.clientWidth + 2
              );
              results.push({
                chip: chip.value, ram: Number(size.value), count: active.length,
                profile: active[0]?.dataset.mmRow, overflow: overflow || root.scrollWidth > innerWidth,
                fields: cols.map(k=>root.querySelector('#mm-' + k).textContent)
              });
            }
          }
          return results;
        }""")
        assert len(rows) == len(plans["rows"])
        for display, plan in zip(rows, plans["rows"], strict=True):
            assert display["count"] == 1 and not display["overflow"]
            assert all(
                display[k] == plan[k] for k in ("chip", "ram", "profile")
            )
            package = plans["profiles"][plan["profile"]]
            assert display["fields"][:4] == [
                package["variant"] + (" + DFlash2" if package["draft"] else ""),
                f"{plan['budget']:g} GiB",
                f"{plan['context']:,}",
                f"{package['weight_bytes'] / 2**30:.2f} GiB",
            ]
            if plan["ram"] == 64:
                assert "DFlash2" in display["fields"][0]
                assert "no published benchmark" in display["fields"][-1]
            exact = plan["chip"] == "M2 Max" and plan["ram"] == 96
            assert ("No on-device result" in display["fields"][-1]) != exact
        browser.close()
