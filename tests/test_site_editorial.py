"""Public reading routes, evidence tables and release history acceptance."""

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
    locations = [node.text for node in sitemap.iterfind(".//{*}loc")]
    assert len(set(locations)) == len(locations)
    assert {editorial.ORIGIN + route for route in site} <= set(locations)
    for post in posts:
        assert post.url in pages["/blog/"]
        assert post.url in pages[f"/blog/{post.category}/"]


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
