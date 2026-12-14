"""Build the static engineering blog, version history and their homepage entries."""

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from html import escape
from statistics import median
from string import Template

import site_casebook
import site_metadata as meta
from release_qualification import version
from site_figures import chart_data, study_data

ORIGIN = meta.ORIGIN
REPO = meta.REPO
CATEGORIES = {
    "comparisons": (
        "Comparisons",
        "Apple silicon comparisons with measured CI tickets, model-loader checks and documented workflows for local apps and servers.",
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
    published: date
    modified: date
    basis: str

    @property
    def figure(self):
        """Return the primary evidence image used on cards and in search metadata."""
        return next(n for n in self.body if n.get("class") == "evidence").find(
            ".//img"
        )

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
        figures = article.findall("figure[@class='evidence']")
        if len(figures) != 1:
            raise ValueError(
                f"Article needs one primary evidence figure: {path}"
            )
        for figure in article.findall("figure"):
            if "data-study" in figure.attrib:
                continue
            img = figure.find(".//img")
            caption = figure.find("figcaption")
            if (
                img is None
                or not re.fullmatch(
                    r"/assets/[a-z0-9./-]+\.(?:png|webp|jpg)",
                    img.get("src", ""),
                )
                or ".." in img.get("src", "")
                or not img.get("alt", "").strip()
                or any(
                    not img.get(k, "").isdigit() or int(img.get(k)) < 1
                    for k in ("width", "height")
                )
                or not text_of(caption)
                or caption.find("a[@href]") is None
            ):
                raise ValueError(
                    f"Figure needs an image, dimensions, alt text, caption and source: {path}"
                )
        event_date = date.fromisoformat(article.attrib["date"])
        published = date.fromisoformat(
            article.get("published", event_date.isoformat())
        )
        modified = date.fromisoformat(
            article.get("modified", published.isoformat())
        )
        basis = article.get("basis", "")
        if modified < published or (
            category == "releases" and published < event_date
        ):
            raise ValueError(f"Invalid publication history in {path}")
        if category == "comparisons" and basis not in {
            "Measured on M2 Max",
            "Local loader check",
            "Documented workflows",
        }:
            raise ValueError(f"Comparison needs its evidence basis in {path}")
        body = tuple(
            el
            for el in article
            if el.tag != "h1" and el.get("class") not in ("dek", "changes")
        )
        posts.append(
            Post(
                category,
                slug,
                event_date,
                title,
                summary,
                changes,
                body,
                published,
                modified,
                basis,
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
    img = post.figure
    basis = " · " + post.basis if post.basis else ""
    when = (
        "Build released " + time_label(post.date)
        if post.category == "releases"
        else time_label(post.published)
    )
    return (
        f'<article class="post-card"><a class="post-permalink" href="{post.url}">'
        f'<img class="post-thumb" src="{escape(img.get("src"))}" width="{img.get("width")}" height="{img.get("height")}" alt="" loading="lazy" decoding="async"/>'
        f'<h3>{escape(post.title)}</h3></a><p class="post-meta">{when}{basis}</p><p>{escape(post.summary)}</p></article>'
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
            else next(
                p
                for p in posts
                if p.category == category
                and (
                    category != "comparisons" or p.basis == "Measured on M2 Max"
                )
            )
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


def study_tables(studies):
    """Render machine-readable numbers alongside the visible evidence figures."""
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


def browser_trial_table(record):
    """Render the paired local form trial from the verified individual runs."""
    runs = record["runs"]
    if [run["backend"] for run in runs] != [
        "control",
        "candidate",
        "candidate",
        "control",
        "control",
        "candidate",
    ] or not all(
        run.get("receipt_verified") is True and run.get("max_processes", 0) >= 2
        for run in runs
    ):
        raise ValueError(
            "The paired browser trial requires six verified sampled runs"
        )

    columns = []
    metrics = (
        ("first_page_ms", "First readable page", 2, "ms"),
        ("form_ms", "Complete form and receipt", 2, "ms"),
        ("peak_tree_rss_mib", "Peak process-tree RSS", 1, "MiB"),
        ("max_processes", "Peak process count", 0, ""),
    )
    for arm in ("control", "candidate"):
        measurements = [r for r in runs if r["backend"] == arm]
        values = []
        for key, _, precision, unit in metrics:
            value = round(median(r[key] for r in measurements), precision)
            if value != record["medians"][arm][key]:
                raise ValueError(
                    f"Browser trial median disagrees with runs: {arm}/{key}"
                )
            values.append(f"{value:,.{precision}f} {unit}".strip())
        columns.append(values)

    rows = "".join(
        f'<tr><th scope="row">{label}</th><td>{control}</td><td>{candidate}</td></tr>'
        for (_, label, _, _), control, candidate in zip(
            metrics, *columns, strict=True
        )
    )
    return (
        '<div class="study-table"><table><caption>Local form on M2 Max · median of three fresh processes per backend</caption>'
        '<thead><tr><th scope="col">Measurement</th>'
        f'<th scope="col">{escape(record["control"])}</th><th scope="col">{escape(record["candidate"])}</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div>"
    )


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


def evidence_figure(node, charts):
    """Lay out the same plotted data as readable text and bars on narrow screens."""
    image = node.find(".//img")
    figure = ET.Element("figure", {"id": "evidence", "class": "evidence"})
    chart = charts.get(image.get("src"))
    if chart is None:
        figure.extend(node)
        return ET.tostring(figure, encoding="unicode", method="html")

    figure.set("class", "evidence responsive-chart")
    small = ET.SubElement(figure, "div", {"class": "compact-chart"})
    ET.SubElement(small, "strong", {"class": "chart-title"}).text = chart.title
    ET.SubElement(
        small, "span", {"class": "chart-context"}
    ).text = chart.subtitle
    if chart.unit:
        ET.SubElement(small, "span", {"class": "chart-unit"}).text = chart.unit
    rows = ET.SubElement(small, "ul")
    if not chart.columns and not chart.status:
        limit = (
            32
            if chart.unit.endswith("out of 32")
            else max(1, max(r[1] for r in chart.rows))
        )
    for label, value, detail in chart.rows:
        row = ET.SubElement(rows, "li")
        ET.SubElement(row, "strong", {"class": "chart-label"}).text = label
        if chart.columns:
            cells = ET.SubElement(row, "dl")
            for column, cell in zip(
                chart.columns[1:], (value, detail), strict=True
            ):
                ET.SubElement(cells, "dt").text = column
                ET.SubElement(cells, "dd").text = cell
            continue
        score = ET.SubElement(row, "b", {"class": "chart-value"})
        if chart.status:
            score.text = f"HTTP {value}"
        else:
            score.text = (
                f"{value:.2f}" if isinstance(value, float) else str(value)
            )
            ET.SubElement(
                row,
                "meter",
                {
                    "min": "0",
                    "max": str(limit),
                    "value": str(value),
                    "aria-hidden": "true",
                },
            )
        if detail:
            ET.SubElement(row, "span", {"class": "chart-detail"}).text = detail
    link = ET.SubElement(
        figure,
        "a",
        {"href": image.get("src"), "aria-label": "Open full-size figure"},
    )
    link.append(image)
    ET.SubElement(
        link, "span", {"class": "chart-action"}
    ).text = "Open full-size figure"
    figure.append(node.find("figcaption"))
    return ET.tostring(figure, encoding="unicode", method="html")


def article_content(post, tables, charts):
    """Render article sections, local anchors and a reading navigation."""
    lead = ""
    sections = []
    contents = []
    ids = set()
    for node in post.body:
        if node.get("class") == "evidence":
            lead = evidence_figure(node, charts)
            continue
        if node.tag == "figure" and "data-study" in node.attrib:
            sections.append(tables[node.attrib["data-study"]])
            continue
        if node.tag == "div" and node.get("data-browser-trial"):
            if (
                post.category != "releases"
                or node.get("data-browser-trial") != post.slug
            ):
                raise ValueError(
                    f"Browser trial and release tag differ on {post.url}"
                )
            sections.append(tables["browser-resources/" + post.slug])
            continue
        if node.tag == "div" and node.get("data-cases"):
            sections.append(tables["cases/" + node.attrib["data-cases"]])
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
            markup = ET.tostring(
                node, encoding="unicode", method="html"
            ).strip()
            if node.tag == "table":
                markup = '<div class="study-table">' + markup + "</div>"
            sections.append(markup)
    name = CATEGORIES[post.category][0]
    if post.category == "releases":
        sections.append(
            f'<p class="release-links"><a href="/changelog/#{post.slug}">View this changelog entry</a></p>'
        )
    byline = f'<a href="{REPO}">EvonWork project</a> · Published {time_label(post.published)}'
    if post.category == "releases":
        byline += f" · Build released {time_label(post.date)} UTC"
    if post.basis:
        byline += f" · {escape(post.basis)}"
    if post.modified > post.published:
        byline += f" · Updated {time_label(post.modified)}"
    return (
        f'<nav class="crumbs" aria-label="Breadcrumb"><a href="/blog/">Blog</a><span aria-hidden="true">/</span><a href="/blog/{post.category}/">{name}</a></nav>'
        f'<article id="article" aria-labelledby="reading-heading"><header class="reading-title"><p class="post-meta">{byline}</p>'
        f'<h1 id="reading-heading">{escape(post.title)}</h1><p class="reading-dek">{escape(post.summary)}</p></header>'
        f'<div class="reading-layout"><div class="article-body lead-visual">{lead}</div><div class="article-body reading-story">{"".join(sections)}</div>'
        f'<nav class="contents" aria-label="On this page"><h2>On this page</h2>{"".join(contents)}</nav></div></article>'
    )


def pages(root, posts):
    """Build index, category and article pages, the changelog and the sitemap."""
    template = Template(
        (root / "website/editorial.html.in").read_text(encoding="utf-8")
    )
    studies = study_data(root)
    tables = study_tables(studies)
    gallery = root / "website/public/assets/releases"
    for trial in sorted(gallery.glob("*/browser-resources.json")):
        tables["browser-resources/" + trial.parent.name] = browser_trial_table(
            json.loads(trial.read_bytes())
        )
    for key, (caption, arms) in studies.items():
        tables["cases/" + key] = site_casebook.casebook(key, caption, arms)
    charts = {
        f"/assets/figures/{key}.png": c for key, c in chart_data(root).items()
    }
    outputs = {}

    def add(url, title, description, content, *, post=None, items=()):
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
        image = (post or (items[0] if items else posts[0])).figure
        outputs[url] = template.substitute(
            title=escape(title),
            description=escape(description, quote=True),
            canonical=ORIGIN + url,
            kind="article" if post else "website",
            sharing=meta.image_tags(
                image.get("src"),
                image.get("alt"),
                image.get("width"),
                image.get("height"),
            ),
            structured=meta.reading_graph(
                url,
                title,
                description,
                post=post,
                items=items,
                category=CATEGORIES[post.category][0] if post else "",
            ),
            navigation="".join(nav),
            content=content,
        )

    for post in posts:
        add(
            post.url,
            post.title,
            post.summary,
            article_content(post, tables, charts),
            post=post,
        )
    groups = {}
    ordered_posts = []
    for key, (name, description) in CATEGORIES.items():
        collection = [p for p in posts if p.category == key]
        if key == "releases":
            collection = releases_in(collection)
        ordered_posts.extend(collection)
        cards = (
            '<div class="article-grid">'
            + "".join(card(p) for p in collection)
            + "</div>"
        )
        groups[key] = (
            f'<section class="desk" aria-labelledby="desk-{key}"><div class="desk-heading">'
            f'<h2 id="desk-{key}"><a href="/blog/{key}/">{name}</a></h2></div>{cards}</section>'
        )
        category_content = cards
        category_items = collection
        if key == "comparisons":
            headings = (
                ("measured", "Measured on M2 Max"),
                ("loader", "Local loader check"),
                ("workflows", "Documented workflows"),
            )
            category_content = (
                '<nav class="comparison-sections" aria-label="Comparison evidence">'
                + "".join(f'<a href="#{k}">{name}</a>' for k, name in headings)
                + "</nav>"
            )
            category_items = []
            for section, label in headings:
                selected = [p for p in collection if p.basis == label]
                category_items.extend(selected)
                selections = "".join(card(p) for p in selected)
                category_content += f'<section class="desk"><h2 id="{section}">{label}</h2><div class="article-grid">{selections}</div></section>'
        add(
            f"/blog/{key}/",
            name,
            description,
            f'<header class="index-title"><h1>{name}</h1><p>{description}</p></header>'
            + category_nav(key)
            + category_content,
            items=category_items,
        )
    intro = "Mac runtime comparisons, guides to 100% local operation and detailed notes for every EvonWork release."
    add(
        "/blog/",
        "Blog",
        intro,
        f'<header class="index-title"><h1>Blog</h1><p>{intro}</p></header>'
        + category_nav("")
        + "".join(groups.values()),
        items=ordered_posts,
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
        items=releases_in(posts),
    )
    contact = (root / "website/discord.html.in").read_text()
    outputs["/discord/"] = contact.replace(
        "<!-- contact metadata -->",
        meta.image_tags(meta.SOCIAL, meta.SOCIAL_ALT, 1200, 630)
        + meta.contact_graph(),
    )
    outputs["/sitemap.xml"] = sitemap(posts, outputs)
    outputs["/blog/feed.xml"] = rss(posts)
    outputs["/llms.txt"] = reading_index(posts)
    for key, (caption, arms) in studies.items():
        outputs[site_casebook.csv_path(key)] = site_casebook.case_csv(
            caption, arms
        )
    return outputs


def sitemap(posts, outputs):
    """List public HTML routes and their article images, with genuine editorial dates."""
    by_url = {p.url: p for p in posts}
    urls = []
    for route in sorted(("/", *outputs)):
        row = "<url><loc>" + escape(meta.absolute(route)) + "</loc>"
        if route in by_url:
            post = by_url[route]
            row += f"<lastmod>{post.modified.isoformat()}</lastmod>"
            for node in post.body:
                for img in node.iter("img"):
                    row += (
                        "<image:image><image:loc>"
                        + escape(meta.absolute(img.get("src")))
                        + "</image:loc></image:image>"
                    )
        urls.append(row + "</url>")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">\n'
        + "\n".join(urls)
        + "\n</urlset>\n"
    )


def rss(posts):
    """Syndicate the actual article publication day, distinct from a backfilled release date."""
    rows = []
    for p in sorted(posts, key=lambda p: p.published, reverse=True):
        url = meta.absolute(p.url)
        rows.append(
            f'<item><title>{escape(p.title)}</title><link>{url}</link><guid isPermaLink="true">{url}</guid><dc:date>{p.published.isoformat()}</dc:date><category>{CATEGORIES[p.category][0]}</category><description>{escape(p.summary)}</description></item>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><title>EvonWork Blog</title><link>'
        + ORIGIN
        + "/blog/</link><description>Local Mac AI comparisons, practices and releases.</description><language>en</language>\n"
        + "\n".join(rows)
        + "\n</channel></rss>\n"
    )


def reading_index(posts):
    """Offer a plain-text map to the same publicly visible pages and their evidence."""
    lines = [
        "# EvonWork",
        "",
        "> An open-source local AI workspace for Apple silicon. EvonBot works with local files. EvonInfer serves the pinned Qwen model.",
        "",
        f"- [Mac runtime measurements]({ORIGIN}/#mac-runtimes): Read the build, date, client count and grading denominator for each workload.",
        f"- [Mac release history]({ORIGIN}/changelog/)",
        f"- [December 10 M2 Max peer trial]({REPO}/blob/01bcdeceebb0be6b2790d86b2498b8996098d9e0/docs/evidence/macos-agent-peers.json) with per-ticket settings, timing and verdicts.",
        f"- [Blog feed]({ORIGIN}/blog/feed.xml)",
        f"- [Project source]({REPO})",
    ]
    for key, (name, _) in CATEGORIES.items():
        lines.extend(["", "## " + name, ""])
        for p in posts:
            if p.category == key:
                basis = " (" + p.basis + ")" if p.basis else ""
                lines.append(
                    f"- [{p.title}]({meta.absolute(p.url)}){basis}. {p.summary}"
                )
    return "\n".join(lines) + "\n"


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
