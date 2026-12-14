"""Public reading routes, evidence tables and release history acceptance."""

import json
import shutil
import sys
import xml.etree.ElementTree as ET
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_editorial as editorial  # noqa: E402
import site_figures  # noqa: E402
import site_metadata  # noqa: E402

POSTS = ROOT / "website/posts"
PUBLIC = ROOT / "website/public"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.references = []
        self.canonicals = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if anchor := values.get("id"):
            assert anchor not in self.ids
            self.ids.add(anchor)
        if tag == "link" and values.get("rel") == "canonical":
            self.canonicals.append(values["href"])
        for attr in ("href", "src"):
            if attr in values:
                self.references.append(values[attr])


@pytest.fixture(scope="module")
def publication():
    posts = editorial.posts_from(POSTS)
    return posts, editorial.pages(ROOT, posts)


def test_permalinks_sources_and_sitemap(publication):
    posts, pages = publication
    editorial.sync(ROOT, posts, pages, write=False)
    site = {k: v for k, v in pages.items() if k.endswith("/")}
    site["/"] = (PUBLIC / "index.html").read_text()
    parsed = {}
    for route, html in site.items():
        inventory = Links()
        inventory.feed(html)
        assert inventory.canonicals == [editorial.ORIGIN + route]
        parsed[route] = inventory

    for route, inventory in parsed.items():
        if route == "/":
            continue
        for reference in inventory.references:
            url = urlsplit(urljoin(editorial.ORIGIN + route, reference))
            if url.netloc != urlsplit(editorial.ORIGIN).netloc:
                continue
            if url.path in parsed:
                if url.fragment:
                    assert url.fragment in parsed[url.path].ids, (
                        route,
                        reference,
                    )
            else:
                assert (PUBLIC / url.path.lstrip("/")).is_file(), (
                    route,
                    reference,
                )

    sitemap = ET.fromstring(pages["/sitemap.xml"])
    locations = [node.text for node in sitemap.iterfind("{*}url/{*}loc")]
    assert len(set(locations)) == len(locations)
    assert {editorial.ORIGIN + route for route in site} <= set(locations)
    assert {
        p.relative_to(PUBLIC).parent.as_posix()
        for p in PUBLIC.rglob("index.html")
    } == {route.strip("/") or "." for route in site}
    for post in posts:
        assert post.url in pages["/blog/"]
        assert post.url in pages[f"/blog/{post.category}/"]


def test_source_figures_publication_dates_and_discovery(publication):
    posts, pages = publication
    images = "{http://www.google.com/schemas/sitemap-image/1.1}"
    sitemap = ET.fromstring(pages["/sitemap.xml"])
    rows = {entry.findtext("{*}loc"): entry for entry in sitemap}
    rss = ET.fromstring(pages["/blog/feed.xml"])
    entries = {
        item.findtext("link"): item for item in rss.findall("channel/item")
    }
    assert len(entries) == len(posts)
    for p in posts:
        url = editorial.ORIGIN + p.url
        assert url in pages["/llms.txt"]
        assert (
            entries[url].findtext("{http://purl.org/dc/elements/1.1/}date")
            == p.published.isoformat()
        )
        assert rows[url].findtext("{*}lastmod") == p.modified.isoformat()
        assert rows[url].findtext(
            f"{images}image/{images}loc"
        ) == editorial.ORIGIN + p.figure.get("src")
        page = site_metadata.PageHead()
        page.feed(pages[p.url])
        nodes = {n["@type"]: n for n in page.graphs[0]["@graph"]}
        assert nodes["BlogPosting"]["datePublished"] == p.published.isoformat()
        assert nodes["ImageObject"]["contentUrl"] == page.meta["og:image"]
        assert nodes["BreadcrumbList"]["itemListElement"][-1]["item"] == url
        assert 'id="evidence"' in pages[p.url]
    preview = next(p for p in posts if p.slug == "v0.1.0-preview.1")
    assert preview.date < preview.published


def test_comparison_index_lists_the_visible_articles_in_reading_order(
    publication,
):
    posts, pages = publication
    comparisons = {p.url for p in posts if p.category == "comparisons"}
    route = "/blog/comparisons/"
    head = site_metadata.PageHead()
    head.feed(pages[route])
    listing = next(
        n for n in head.graphs[0]["@graph"] if n["@type"] == "ItemList"
    )
    links = Links()
    links.feed(pages[route])
    visible = [r for r in links.references if r in comparisons]
    assert len(set(visible)) == len(comparisons)
    assert [r["url"] for r in listing["itemListElement"]] == [
        editorial.ORIGIN + r for r in visible
    ]


def test_browser_trial_checks_medians_and_completed_tasks():
    ledger = PUBLIC / "assets/releases/v0.4.0/browser-resources.json"
    record = json.loads(ledger.read_bytes())
    assert "115.1 MiB" in editorial.browser_trial_table(record)
    record["medians"]["candidate"]["first_page_ms"] += 1
    with pytest.raises(ValueError, match="median disagrees"):
        editorial.browser_trial_table(record)
    record["runs"][0]["receipt_verified"] = False
    with pytest.raises(ValueError, match="six verified"):
        editorial.browser_trial_table(record)


def test_gate_rejects_missing_evidence_and_bad_search_metadata(
    publication, tmp_path
):
    posts, pages = publication
    directory = tmp_path / "posts"
    shutil.copytree(POSTS, directory)
    path = next(directory.glob("best-practices/*.html"))
    path.write_text(
        path.read_text().replace('class="evidence"', 'class="other"')
    )
    with pytest.raises(ValueError, match="primary evidence figure"):
        editorial.posts_from(directory)
    home = (PUBLIC / "index.html").read_text()
    tag = editorial.releases_in(posts)[0].slug
    with pytest.raises(ValueError, match="structured data"):
        site_metadata.audit(
            PUBLIC,
            home.replace("application/ld+json", "text/plain"),
            pages,
            posts,
            tag,
        )
    with pytest.raises(ValueError, match="metadata"):
        site_metadata.audit(
            PUBLIC,
            home.replace("max-image-preview:large", "noindex"),
            pages,
            posts,
            tag,
        )


def test_chart_fingerprint_detects_stale_measurements(monkeypatch):
    original = site_figures.chart_data(ROOT)
    chart = original["native-dec11"]
    from dataclasses import replace

    original["native-dec11"] = replace(
        chart, rows=(("Different trial", 99, "1/1"),)
    )
    monkeypatch.setattr(site_figures, "chart_data", lambda root: original)
    with pytest.raises(ValueError, match="Stale chart data"):
        site_figures.check_charts(ROOT)


def test_json_ld_round_trips_publisher_text():
    text = 'Quoted "title" with </script> & <tags>'
    markup = site_metadata.jsonld([{"name": text}])
    assert markup.count("</script>") == 1
    assert (
        json.loads(markup.split(">", 1)[1].rsplit("<", 1)[0])["@graph"][0][
            "name"
        ]
        == text
    )


def test_each_release_reaches_home_changelog_and_tag(publication):
    posts, pages = publication
    releases = editorial.releases_in(posts)
    expected = {
        p.stem
        for lane in ("benchmarks", "releases")
        for p in (PUBLIC / lane).glob("v*.json")
    }
    editorial.release_coverage(posts, expected)
    home = editorial.home_sections(posts)
    assert releases[0].url in home
    assert (
        "100% local" in home and "100% local" in pages["/blog/best-practices/"]
    )
    changelog = (ROOT / "CHANGELOG.md").read_text()
    for post in releases:
        release_url = f"{editorial.REPO}/releases/tag/{post.slug}"
        assert release_url in pages[post.url]
        assert release_url in pages["/changelog/"]
        assert f"/changelog/#{post.slug}" in pages[post.url]
        assert post.url in changelog
        for change in post.changes:
            assert f"<li>{escape(change)}</li>" in pages["/changelog/"]
            assert f"- {change}" in changelog


def test_missing_release_wrong_tag_and_wrong_utc_day_fail(
    publication, tmp_path
):
    posts, _ = publication
    releases = editorial.releases_in(posts)
    records = [
        {"tag_name": p.slug, "published_at": f"{p.date}T23:59:59Z"}
        for p in releases
    ]
    editorial.published_dates(posts, records)
    with pytest.raises(ValueError, match="Missing.*v1.0.0"):
        editorial.published_dates(
            posts,
            [
                *records,
                {"tag_name": "v1.0.0", "published_at": "2026-12-22T00:00:00Z"},
            ],
        )
    records[0]["published_at"] = "2000-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="date differs"):
        editorial.published_dates(posts, records)

    directory = tmp_path / "posts"
    shutil.copytree(POSTS, directory)
    p = releases[0]
    source = directory / "releases" / (p.slug + ".html")
    article = source.read_text()
    source.write_text(article.replace('class="changes"', 'class="notes"'))
    with pytest.raises(ValueError, match="release changes"):
        editorial.posts_from(directory)
    source.write_text(
        article.replace(f"/releases/tag/{p.slug}", "/releases/latest")
    )
    with pytest.raises(ValueError, match="exact GitHub release"):
        editorial.posts_from(directory)


def test_stale_artifacts_and_removed_articles_fail(publication, tmp_path):
    posts, pages = publication
    root_history = tmp_path / "CHANGELOG.md"
    root_history.write_text(
        f"Operator notes\n{editorial.START}\n{editorial.END}\n"
    )
    editorial.sync(tmp_path, posts, pages, write=True)
    public = tmp_path / "website/public"
    for name in ("changelog/index.html", "blog/index.html", "sitemap.xml"):
        path = public / name
        path.write_text("old")
        with pytest.raises(ValueError, match="Stale or missing"):
            editorial.sync(tmp_path, posts, pages, write=False)
        editorial.sync(tmp_path, posts, pages, write=True)
    root_history.write_text(
        root_history.read_text().replace(
            editorial.releases_in(posts)[0].date.isoformat(), "2001-01-01"
        )
    )
    with pytest.raises(ValueError, match="CHANGELOG.md"):
        editorial.sync(tmp_path, posts, pages, write=False)
    editorial.sync(tmp_path, posts, pages, write=True)
    assert root_history.read_text().startswith("Operator notes")
    (public / "blog/old.html").write_text("unlisted")
    with pytest.raises(ValueError, match="unlisted"):
        editorial.sync(tmp_path, posts, pages, write=False)


def test_comparison_tables_use_the_dated_cases(publication):
    _, pages = publication
    for slug, reference in {
        "evoninfer-and-cached-nanoattention": (
            "32/32",
            "44.72",
            "26/32",
            "28.97",
        ),
        "evoninfer-and-omlx-tail-latency": (
            "32/32",
            "22.07 s",
            "28/32",
            "42.75 s",
        ),
        "llama-cpp-and-ollama-tool-contract": ("3/32", "1.27", "0/32", "0.00"),
    }.items():
        page = pages[f"/blog/comparisons/{slug}/"]
        assert "four clients on M2 Max" in page
        assert all(f"<td>{v}</td>" in page for v in reference)
        assert "data-study" not in page


def test_upstream_product_screenshots_match_their_credited_sources():
    import hashlib

    folder = PUBLIC / "assets/comparisons"
    sources = json.loads((folder / "sources.json").read_bytes())
    used = set()
    for path in (POSTS / "comparisons").glob("*.html"):
        article = ET.parse(path)
        for figure in article.findall("figure"):
            image = figure.find(".//img")
            if image is None or not image.get("src", "").startswith(
                "/assets/comparisons/"
            ):
                continue
            name = Path(image.attrib["src"]).stem
            source = sources[name]
            data = (folder / (name + ".webp")).read_bytes()
            assert hashlib.sha256(data).hexdigest() == source["sha256"]
            assert (image.get("width"), image.get("height")) == (
                str(source["width"]),
                str(source["height"]),
            )
            assert source["source"] in {
                a.get("href") for a in figure.findall("figcaption/a")
            }
            assert source["credit"] and len(source["original_sha256"]) == 64
            used.add(name)
    assert used == set(sources)


def test_downloadable_cases_match_every_seed_and_verdict(publication):
    import csv
    import io

    import site_casebook

    posts, pages = publication
    for key, (_, arms) in site_figures.study_data(ROOT).items():
        path = site_casebook.csv_path(key)
        rows = list(csv.DictReader(io.StringIO(pages[path])))
        published_cases = [
            (
                r["runtime"],
                int(r["seed"]),
                int(r["ticket"]),
                r["input_sha256"],
                r["passed"] == "true",
                float(r["ticket_wall_s"]),
                r["grader_error"],
            )
            for r in rows
        ]
        assert published_cases == [
            (
                name,
                run["seed"],
                c["index"],
                c["input_sha256"],
                c["passed"],
                c["wall_s"],
                c["failure"] or "",
            )
            for name, data in arms
            for run in data["seeds"]
            for c in run["cases"]
        ]
        measured_pages = [
            pages[p.url]
            for p in posts
            if any(n.get("data-cases") == key for n in p.body)
        ]
        assert measured_pages and all(path in text for text in measured_pages)
