"""Build the static engineering blog, version history and their homepage entries."""

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from html import escape
from string import Template

from release_qualification import version
from score_agent_trials import pool_trials

ORIGIN = "https://evonwork.vercel.app"
REPO = "https://github.com/flyinweb/evoninfer"
CATEGORIES = {
    "comparisons": (
        "Comparisons",
        "Matched workloads, runtime settings and measured results on Mac.",
    ),
    "best-practices": (
        "Best practices",
        "100% local operations on Mac. Install offline, limit access to sensitive files and diagnose requests on the device.",
    ),
    "releases": (
        "Release deep dives",
        "What shipped, how to upgrade and what each installer was tested against.",
    ),
}
START = "<!-- generated release history -->"
END = "<!-- end generated release history -->"


@dataclass(frozen=True)
class Post:
    """One dated, directly addressable article and its optional release summary."""

    category: str
    slug: str
    date: date
    title: str
    summary: str
    changes: tuple
    body: tuple

    @property
    def url(self):
        """Return the public permalink, independent of the article title."""
        return f"/blog/{self.category}/{self.slug}/"


def text_of(node):
    """Read editorial text without carrying HTML whitespace into metadata."""
    return (
        " ".join("".join(node.itertext()).split()) if node is not None else ""
    )


def posts_from(directory):
    """Parse one maintained source per article, including the changelog bullets."""
    posts = []
    for path in sorted(directory.glob("*/*.html")):
        category, slug = path.parent.name, path.stem
        if category not in CATEGORIES:
            raise ValueError(f"Unknown blog category in {path}")
        if category == "releases":
            version(slug)
        elif not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug):
            raise ValueError(f"Invalid article slug in {path}")
        try:
            article = ET.parse(path).getroot()
        except ET.ParseError as exc:
            raise ValueError(
                f"Invalid article markup in {path}: {exc}"
            ) from exc
        title = text_of(article.find("h1"))
        summary = text_of(article.find("p[@class='dek']"))
        changes = tuple(
            text_of(li) for li in article.findall("ul[@class='changes']/li")
        )
        if (
            article.tag != "article"
            or not title
            or not summary
            or not article.findall("h2")
            or (category == "releases") != bool(changes)
            or any(not bullet for bullet in changes)
        ):
            raise ValueError(
                f"Missing article title, summary, sections or release changes in {path}"
            )
        links = {a.get("href") for a in article.findall(".//a[@href]")}
        if not links:
            raise ValueError(
                f"Article needs a reader-verifiable source: {path}"
            )
        if (
            category == "releases"
            and f"{REPO}/releases/tag/{slug}" not in links
        ):
            raise ValueError(
                f"Missing link to the exact GitHub release in {path}"
            )
        body = tuple(
            el
            for el in article
            if el.tag != "h1" and el.get("class") not in ("dek", "changes")
        )
        posts.append(
            Post(
                category,
                slug,
                date.fromisoformat(article.attrib["date"]),
                title,
                summary,
                changes,
                body,
            )
        )
    if {p.category for p in posts} != set(CATEGORIES):
        raise ValueError("The blog must publish all three editorial categories")
    return sorted(
        posts, key=lambda p: (-p.date.toordinal(), p.title.casefold())
    )


def releases_in(posts):
    """List released builds from newest to oldest using the release version rules."""
    return sorted(
        (p for p in posts if p.category == "releases"),
        key=lambda p: version(p.slug),
        reverse=True,
    )


def release_coverage(posts, expected):
    """Require an article and substantive changelog entry for every qualified tag."""
    actual = {p.slug for p in releases_in(posts)}
    if actual != set(expected):
        raise ValueError(
            f"Release deep dive and changelog coverage differs. Missing {sorted(set(expected) - actual)}, extra {sorted(actual - set(expected))}"
        )


def published_dates(posts, releases):
    """Check archived release dates against GitHub's published UTC dates."""
    public = {r["tag_name"]: r["published_at"][:10] for r in releases}
    release_coverage(posts, public)
    for post in releases_in(posts):
        if post.date.isoformat() != public[post.slug]:
            raise ValueError(
                f"Changelog date differs from the public GitHub release for {post.slug}"
            )


def time_label(value):
    """Render an unambiguous human date and its machine-readable form."""
    return f'<time datetime="{value.isoformat()}">{value:%b} {value.day}, {value.year}</time>'


def card(post):
    """Render a linked article summary with its publication date."""
    return (
        f'<article class="post-card"><p class="post-meta">{time_label(post.date)}</p>'
        f'<h3><a href="{post.url}">{escape(post.title)}</a></h3><p>{escape(post.summary)}</p></article>'
    )


def release_row(post, *, full):
    """Link a release to its article and optionally show its recorded changes."""
    heading = "h2" if full else "h3"
    bullets = "".join(f"<li>{escape(item)}</li>" for item in post.changes)
    details = (
        (
            f'<ul>{bullets}</ul><div class="release-links"><a href="{post.url}">Read the deep dive</a>'
            f'<a href="{REPO}/releases/tag/{post.slug}">GitHub release</a></div>'
        )
        if full
        else ""
    )
    return (
        f'<article class="release-row" id="{post.slug}"><div class="release-date">{time_label(post.date)}'
        f'<span>{post.slug}</span></div><div><{heading}><a href="{post.url}">{escape(post.title)}</a>'
        f"</{heading}>{details}</div></article>"
    )


def home_sections(posts):
    """Show an article from each desk and the three latest releases on the homepage."""
    cards = []
    for category, (name, _) in CATEGORIES.items():
        post = (
            releases_in(posts)[0]
            if category == "releases"
            else next(p for p in posts if p.category == category)
        )
        label = name + " · 100% local" if category == "best-practices" else name
        cards.append(
            f'<div class="desk-preview"><a class="desk-name" href="/blog/{category}/">{label}</a>{card(post)}</div>'
        )
    rows = "".join(release_row(p, full=False) for p in releases_in(posts)[:3])
    return (
        '<section id="blog" class="section shell pub-section" aria-labelledby="blog-heading">'
        '<div class="pub-heading"><h2 id="blog-heading">Blog</h2><a class="text-link" href="/blog/">All articles</a></div>'
        f'<div class="desk-grid">{"".join(cards)}</div></section>'
        '<section id="changelog" class="section shell pub-section" aria-labelledby="changelog-heading">'
        '<div class="pub-heading"><h2 id="changelog-heading">Changelog</h2><a class="text-link" href="/changelog/">Full changelog</a></div>'
        f'<div class="release-list">{rows}</div></section>'
    )


def study_tables(root):
    """Recompute the dated comparison tables from their pinned case-level evidence."""
    directory = root / "docs/evidence"

    def frozen(name, checksum):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(
                f"The dated article needs the original study: {name}"
            )
        return json.loads(raw)

    peers = frozen(
        "macos-agent-peers.json",
        "93ada44e3a4091af150298cb88177a5449a2b74acd45e5ccd4ec9d65f47dde3c",
    )
    native = frozen(
        "m2max-candidate-release-source-timing.json",
        "fb6d65e7d79e8832f872d36c1f11e71bc09a92acf4ce7ad5cc9fb6089ee64548",
    )
    reference = json.loads((directory / "qualified-agents.json").read_bytes())
    workload = peers["workload"]

    def peer(name):
        trials = [
            dict(
                t,
                clients=workload["clients"],
                jobs=workload["jobs_per_seed"],
                reference_lines=workload["reference_lines"],
            )
            for t in peers["arms"][name]["seeds"]
        ]
        return pool_trials(trials, reference)

    paired = [t for t in native["trials"] if t["seed"] in workload["seeds"]]

    def arm(key):
        return pool_trials([t[key] for t in paired], reference)

    studies = {
        "native-dec11": (
            "December 11, 2026 · Development seeds",
            [
                ("EvonInfer throughput source build", arm("fused")),
                ("nanoattention 0.3.77 · cache on", arm("stock")),
            ],
        ),
        "omlx-dec10": (
            "December 10, 2026 · MLX target and draft",
            [
                ("EvonInfer 0.1.0 packaged engine", peer("evon")),
                ("oMLX 0.8.6rc1", peer("omlx")),
            ],
        ),
        "gguf-dec10": (
            "December 10, 2026 · GGUF target and draft",
            [
                ("llama.cpp b13104", peer("llama")),
                ("Ollama 0.40.21", peer("ollama")),
            ],
        ),
    }
    tables = {}
    for key, (caption, rows) in studies.items():
        cells = "".join(
            f'<tr><th scope="row">{escape(name)}</th><td>{v["passed"]}/{v["requested"]}</td><td>{v["correct_per_minute"]:.2f}</td><td>{v["p95_job_s"]:.2f} s</td></tr>'
            for name, v in rows
        )
        tables[key] = (
            f'<div class="study-table"><table><caption>{caption} · four clients on M2 Max</caption>'
            '<thead><tr><th scope="col">Runtime</th><th scope="col">Passed</th><th scope="col">Correct jobs/min</th><th scope="col">P95 ticket</th></tr></thead>'
            f"<tbody>{cells}</tbody></table></div>"
        )
    return tables


def category_nav(active):
    """Generate ordinary links so category selection works without JavaScript."""
    choices = {
        "": "All articles",
        **{k: value[0] for k, value in CATEGORIES.items()},
    }
    links = []
    for key, name in choices.items():
        current = ' aria-current="page"' if active == key else ""
        href = "/blog/" + (key + "/" if key else "")
        links.append(f'<a href="{href}"{current}>{name}</a>')
    return (
        '<nav class="category-nav" aria-label="Blog categories">'
        + "".join(links)
        + "</nav>"
    )


def article_content(post, tables):
    """Render article sections, local anchors and a reading navigation."""
    sections = []
    contents = []
    ids = set()
    for node in post.body:
        if node.tag == "figure" and "data-study" in node.attrib:
            sections.append(tables[node.attrib["data-study"]])
            continue
        if node.tag == "h2":
            label = text_of(node)
            anchor = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
            if not anchor or anchor in ids:
                raise ValueError(
                    f"Ambiguous heading anchor in {post.url}: {label}"
                )
            ids.add(anchor)
            sections.append(f'<h2 id="{anchor}">{escape(label)}</h2>')
            contents.append(f'<a href="#{anchor}">{escape(label)}</a>')
        else:
            sections.append(
                ET.tostring(node, encoding="unicode", method="html").strip()
            )
    name = CATEGORIES[post.category][0]
    date_label = "Released" if post.category == "releases" else "Published"
    if post.category == "releases":
        sections.append(
            f'<p class="release-links"><a href="/changelog/#{post.slug}">View this changelog entry</a></p>'
        )
    return (
        f'<nav class="crumbs" aria-label="Breadcrumb"><a href="/blog/">Blog</a><span aria-hidden="true">/</span><a href="/blog/{post.category}/">{name}</a></nav>'
        f'<header class="reading-title"><p class="post-meta">{date_label} {time_label(post.date)}</p>'
        f'<h1>{escape(post.title)}</h1><p class="reading-dek">{escape(post.summary)}</p></header>'
        f'<div class="reading-layout"><article class="article-body" aria-label="{escape(post.title, quote=True)}">{"".join(sections)}</article>'
        f'<nav class="contents" aria-label="On this page"><h2>On this page</h2>{"".join(contents)}</nav></div>'
    )


def pages(root, posts):
    """Build index, category and article pages, the changelog and the sitemap."""
    template = Template(
        (root / "website/editorial.html.in").read_text(encoding="utf-8")
    )
    tables = study_tables(root)
    outputs = {}

    def add(url, title, description, content, *, article=False):
        nav = []
        for href, label in (("/blog/", "Blog"), ("/changelog/", "Changelog")):
            current = (
                ' aria-current="page"'
                if href == url
                else (
                    ' aria-current="location"' if url.startswith(href) else ""
                )
            )
            nav.append(f'<a href="{href}"{current}>{label}</a>')
        outputs[url] = template.substitute(
            title=escape(title),
            description=escape(description, quote=True),
            canonical=ORIGIN + url,
            kind="article" if article else "website",
            navigation="".join(nav),
            content=content,
        )

    for post in posts:
        add(
            post.url,
            post.title,
            post.summary,
            article_content(post, tables),
            article=True,
        )
    groups = {}
    for key, (name, description) in CATEGORIES.items():
        collection = [p for p in posts if p.category == key]
        if key == "releases":
            collection = releases_in(collection)
        cards = (
            '<div class="article-grid">'
            + "".join(card(p) for p in collection)
            + "</div>"
        )
        groups[key] = (
            f'<section class="desk" aria-labelledby="desk-{key}"><div class="desk-heading">'
            f'<h2 id="desk-{key}"><a href="/blog/{key}/">{name}</a></h2></div>{cards}</section>'
        )
        add(
            f"/blog/{key}/",
            name,
            description,
            f'<header class="index-title"><h1>{name}</h1><p>{description}</p></header>'
            + category_nav(key)
            + cards,
        )
    intro = "Mac runtime comparisons, guides to 100% local operation and detailed notes for every EvonWork release."
    add(
        "/blog/",
        "Blog",
        intro,
        f'<header class="index-title"><h1>Blog</h1><p>{intro}</p></header>'
        + category_nav("")
        + "".join(groups.values()),
    )
    intro = "Release history for the EvonWork Mac client. Dates are in UTC."
    add(
        "/changelog/",
        "Changelog",
        intro,
        f'<header class="index-title"><h1>Changelog</h1><p>{intro}</p></header>'
        + '<div class="release-list">'
        + "".join(release_row(p, full=True) for p in releases_in(posts))
        + "</div>",
    )
    locs = (
        "<url><loc>" + ORIGIN + path + "</loc></url>"
        for path in sorted(("/", "/discord/", *outputs))
    )
    outputs["/sitemap.xml"] = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(locs)
        + "\n</urlset>\n"
    )
    return outputs


def repo_changelog(path, posts):
    """Replace only the marked public-release history, preserving other project notes."""
    original = path.read_text(encoding="utf-8")
    if (
        original.count(START) != 1
        or original.count(END) != 1
        or original.index(END) < original.index(START)
    ):
        raise ValueError(
            "Missing or ambiguous generated release history in CHANGELOG.md"
        )
    pieces = []
    for post in releases_in(posts):
        pieces.append(
            f"## {post.slug} · {post.date.isoformat()}\n\n"
            + "\n".join("- " + bullet for bullet in post.changes)
            + f"\n\n[Release deep dive]({ORIGIN}{post.url}) · [GitHub release]({REPO}/releases/tag/{post.slug})"
        )
    return (
        original.split(START)[0]
        + START
        + "\n\n"
        + "\n\n".join(pieces)
        + "\n\n"
        + END
        + original.split(END)[1]
    )


def destinations(public, outputs):
    """Map canonical routes to the static files served by Vercel."""
    return {
        route: public / route.lstrip("/") / "index.html"
        if route.endswith("/")
        else public / route.lstrip("/")
        for route in outputs
    }


def sync(root, posts, outputs, *, write):
    """Fail on stale public pages, orphan articles or an out-of-date repository changelog."""
    public = root / "website/public"
    dest = destinations(public, outputs)
    orphans = {
        p
        for folder in ("blog", "changelog")
        for p in (public / folder).rglob("*.html")
    } - set(dest.values())
    if orphans:
        raise ValueError(
            "Remove unlisted public editorial pages: "
            + ", ".join(str(p.relative_to(public)) for p in sorted(orphans))
        )
    documents = {dest[route]: page for route, page in outputs.items()}
    changelog = root / "CHANGELOG.md"
    documents[changelog] = repo_changelog(changelog, posts)
    for path, page in documents.items():
        if path.is_file() and path.read_bytes() == page.encode():
            continue
        if not write:
            raise ValueError(
                f"Stale or missing {path.relative_to(root)}. Run make site-render."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page, encoding="utf-8")
