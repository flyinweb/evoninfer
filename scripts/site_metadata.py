"""Describe the public Mac site and its sources using crawlable page metadata."""

import json
from html import escape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

ORIGIN = "https://evonwork.vercel.app"
REPO = "https://github.com/flyinweb/evoninfer"
PROJECT = {
    "@type": "Organization",
    "@id": ORIGIN + "/#project",
    "name": "EvonWork",
    "url": ORIGIN + "/",
    "sameAs": [REPO],
}
SITE = {
    "@type": "WebSite",
    "@id": ORIGIN + "/#website",
    "name": "EvonWork",
    "url": ORIGIN + "/",
    "inLanguage": "en",
    "publisher": {"@id": PROJECT["@id"]},
}
SOCIAL = "/assets/evonwork-local-and-shared.jpg"
SOCIAL_ALT = "A personal MacBook and a headless Mac Studio shared across three EvonBot workspaces."


def absolute(path):
    """Resolve a verified public route or source against the production origin."""
    return urljoin(ORIGIN + "/", path)


def jsonld(nodes):
    """Encode raw JSON inside a non-executable HTML data block."""
    data = json.dumps(
        {"@context": "https://schema.org", "@graph": nodes},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        '<script type="application/ld+json">'
        + data.replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
        + "</script>"
    )


def page_node(route, title, description, kind="WebPage"):
    """Build a public page identity shared by its canonical and graph."""
    return {
        "@type": kind,
        "@id": absolute(route) + "#page",
        "url": absolute(route),
        "name": title,
        "description": description,
        "inLanguage": "en",
        "isPartOf": {"@id": SITE["@id"]},
    }


def breadcrumbs(route, items):
    """Describe the same reading path as the linked category navigation."""
    return {
        "@type": "BreadcrumbList",
        "@id": absolute(route) + "#breadcrumbs",
        "itemListElement": [
            {
                "@type": "ListItem",
                "position": i,
                "name": label,
                "item": absolute(href),
            }
            for i, (label, href) in enumerate(items, 1)
        ],
    }


def image_tags(path, alt, width, height):
    """Publish the actual representative image for link previews."""
    src = escape(absolute(path), quote=True)
    alt = escape(alt, quote=True)
    return (
        f'<meta property="og:image" content="{src}"/><meta property="og:image:width" content="{width}"/>'
        f'<meta property="og:image:height" content="{height}"/><meta property="og:image:alt" content="{alt}"/>'
        f'<meta name="twitter:card" content="summary_large_image"/><meta name="twitter:image" content="{src}"/>'
        f'<meta name="twitter:image:alt" content="{alt}"/>'
    )


def home_graph(data):
    """Relate the product, source and signed downloadable version to the homepage."""
    page = page_node(
        "/",
        "EvonWork for Mac",
        "Local Qwen inference and a workspace agent for Apple silicon.",
    )
    software = {
        "@type": "SoftwareApplication",
        "@id": ORIGIN + "/#evonwork",
        "name": "EvonWork",
        "url": ORIGIN + "/",
        "applicationCategory": "DeveloperApplication",
        "operatingSystem": "macOS 15 or later on Apple silicon",
        "softwareVersion": data["tag"].removeprefix("v"),
        "downloadUrl": f"{REPO}/releases/download/{data['tag']}/{data['image']}",
        "featureList": [
            "EvonBot local file tools",
            "EvonInfer local inference API",
            "Per-request performance traces",
        ],
        "publisher": {"@id": PROJECT["@id"]},
        "image": absolute(SOCIAL),
    }
    code = {
        "@type": "SoftwareSourceCode",
        "@id": ORIGIN + "/#source-code",
        "name": "EvonInfer",
        "codeRepository": REPO,
        "license": REPO + "/blob/main/LICENSE",
        "targetProduct": {"@id": software["@id"]},
    }
    page["mainEntity"] = {"@id": software["@id"]}
    return jsonld([PROJECT, SITE, page, software, code])


def reading_graph(
    route, title, description, *, post=None, items=(), category=""
):
    """Publish article provenance or a list of the entries visible on an archive page."""
    url = absolute(route)
    page = page_node(
        route, title, description, "WebPage" if post else "CollectionPage"
    )
    trail = [("EvonWork", "/")]
    if route.startswith("/blog/") and route != "/blog/":
        trail.append(("Blog", "/blog/"))
    if post:
        trail.append((category, f"/blog/{post.category}/"))
    trail.append((title, route))
    crumb = breadcrumbs(route, trail)
    page["breadcrumb"] = {"@id": crumb["@id"]}
    nodes = [PROJECT, SITE, page, crumb]
    if post:
        figure = post.figure
        img_url = absolute(figure.get("src"))
        image = {
            "@type": "ImageObject",
            "@id": url + "#figure",
            "contentUrl": img_url,
            "url": img_url,
            "width": int(figure.get("width")),
            "height": int(figure.get("height")),
            "caption": figure.get("alt"),
        }
        blog = {
            "@type": "BlogPosting",
            "@id": url + "#article",
            "url": url,
            "mainEntityOfPage": {"@id": page["@id"]},
            "headline": post.title,
            "description": post.summary,
            "datePublished": post.published.isoformat(),
            "dateModified": post.modified.isoformat(),
            "author": {"@id": PROJECT["@id"]},
            "publisher": {"@id": PROJECT["@id"]},
            "inLanguage": "en",
            "articleSection": category,
            "image": {"@id": image["@id"]},
            "citation": list(
                dict.fromkeys(
                    absolute(a.get("href"))
                    for node in post.body
                    for a in node.iter("a")
                    if a.get("href")
                    and (
                        a.get("href").startswith("https://")
                        or a.get("href").startswith("/benchmarks/")
                    )
                )
            ),
        }
        page.update(
            mainEntity={"@id": blog["@id"]},
            primaryImageOfPage={"@id": image["@id"]},
        )
        nodes.extend([image, blog])
    else:
        listing = {
            "@type": "ItemList",
            "@id": url + "#entries",
            "itemListElement": [
                {
                    "@type": "ListItem",
                    "position": i,
                    "name": p.title,
                    "url": absolute(p.url),
                }
                for i, p in enumerate(items, 1)
            ],
        }
        page["mainEntity"] = {"@id": listing["@id"]}
        nodes.append(listing)
    return jsonld(nodes)


def contact_graph():
    """Identify the public feedback page and its operator."""
    page = page_node(
        "/discord/",
        "Discord feedback",
        "Community feedback for EvonWork on Mac.",
        "ContactPage",
    )
    page["about"] = {"@id": PROJECT["@id"]}
    return jsonld([PROJECT, SITE, page])


class PageHead(HTMLParser):
    """Read the metadata that a crawler receives without running JavaScript."""

    def __init__(self):
        super().__init__()
        self.meta = {}
        self.canonical = []
        self.graphs = []
        self.read_json = False
        self.first_headings = 0
        self.titles = []
        self.read_title = False

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "meta":
            self.meta[values.get("name") or values.get("property")] = (
                values.get("content", "")
            )
        elif tag == "link" and values.get("rel") == "canonical":
            self.canonical.append(values.get("href"))
        elif tag == "script" and values.get("type") == "application/ld+json":
            self.read_json = True
        elif tag == "title":
            self.read_title = True
        elif tag == "h1":
            self.first_headings += 1

    def handle_data(self, data):
        if self.read_json:
            self.graphs.append(json.loads(data))
        if self.read_title:
            self.titles.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.read_json = False
        elif tag == "title":
            self.read_title = False


def audit(public, homepage, outputs, posts, tag):
    """Require visible evidence, canonical URLs, readable metadata and crawlable images."""
    pages = {
        "/": homepage,
        **{r: v for r, v in outputs.items() if r.endswith("/")},
    }
    articles = {p.url: p for p in posts}
    titles, summaries = set(), set()
    for route, body in pages.items():
        url = absolute(route)
        head = PageHead()
        head.feed(body)
        tags = head.meta
        title, description = (
            "".join(head.titles).strip(),
            tags.get("description", "").strip(),
        )
        if (
            head.first_headings != 1
            or not title
            or not description
            or title in titles
            or description in summaries
            or head.canonical != [url]
            or tags.get("og:url") != url
            or not tags.get("og:title")
            or not tags.get("og:description")
            or "noindex" in tags.get("robots", "").lower()
            or tags.get("twitter:card") != "summary_large_image"
        ):
            raise ValueError(
                f"Incomplete or duplicate public search metadata on {route}"
            )
        titles.add(title)
        summaries.add(description)
        social = urlsplit(tags.get("og:image", ""))
        if (
            social.netloc != urlsplit(ORIGIN).netloc
            or social.scheme != "https"
            or not tags.get("og:image:alt")
            or not (public / social.path.lstrip("/")).is_file()
        ):
            raise ValueError(f"Missing public preview image for {route}")
        if (
            len(head.graphs) != 1
            or head.graphs[0].get("@context") != "https://schema.org"
        ):
            raise ValueError(f"Missing or ambiguous structured data on {route}")
        nodes = {node["@type"]: node for node in head.graphs[0]["@graph"]}
        if not any(
            n.get("url") == url and n.get("@id") == url + "#page"
            for n in nodes.values()
        ):
            raise ValueError(f"Structured page identity differs on {route}")
        if route == "/" and nodes.get("SoftwareApplication", {}).get(
            "softwareVersion"
        ) != tag.removeprefix("v"):
            raise ValueError(
                "The search metadata must name the qualified Mac release"
            )
        if route in articles:
            p = articles[route]
            article = nodes.get("BlogPosting", {})
            if (
                article.get("headline") != p.title
                or article.get("description") != p.summary
                or article.get("datePublished") != p.published.isoformat()
                or article.get("dateModified") != p.modified.isoformat()
                or not article.get("citation")
                or nodes.get("ImageObject", {}).get("contentUrl")
                != absolute(p.figure.get("src"))
                or social.path != p.figure.get("src")
                or "BreadcrumbList" not in nodes
            ):
                raise ValueError(
                    f"Article and structured evidence disagree on {route}"
                )
            for node in p.body:
                for image in node.iter("img"):
                    if not (public / image.get("src").lstrip("/")).is_file():
                        raise ValueError(f"Missing article image on {route}")
                key = node.get("data-study") or node.get("data-figure")
                if key and p.figure.get("src") != f"/assets/figures/{key}.png":
                    raise ValueError(
                        f"The evidence chart and its table differ on {route}"
                    )
    robots = RobotFileParser()
    robots.parse((public / "robots.txt").read_text().splitlines())
    if absolute("/sitemap.xml") not in (robots.site_maps() or []) or any(
        not robots.can_fetch("*", absolute(r)) for r in pages
    ):
        raise ValueError(
            "Public pages and the sitemap must be discoverable in robots.txt"
        )
