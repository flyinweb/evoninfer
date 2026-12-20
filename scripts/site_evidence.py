"""Render and lint public release claims against graded cases and the GitHub asset."""

import argparse
import hashlib
import html
import json
import math
import os
import re
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from pathlib import Path

import release_surfaces
import site_editorial
import site_mac_matrix
import site_metadata
from desktop_updates import BUILD, NAMESPACE, RELEASE, release_highlights
from desktop_updates import PUBLIC as UPDATE_KEY
from perf_journal import check as check_journal
from release_qualification import (
    PROTOCOL,
    TAG,
    check_daily,
    kernel_hash,
    receipt_files,
    sha256,
    version,
)
from score_agent_trials import pool_trials
from site_comparison import (
    comparison_values,
    latest_quality,
    measured_profiles,
    source_url,
)
from site_figures import check_charts
from site_history import historical_values
from site_peak import peak_values

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"
PUBLIC = SITE / "public"
REPO = "https://api.github.com/repos/flyinweb/evoninfer"


def load(path):
    """Read one checked-in JSON record."""
    return json.loads(path.read_text(encoding="utf-8"))


def current_record():
    """Select the most recent release in the append-only artifact ledger."""
    paths = list((PUBLIC / "benchmarks").glob("v*.json"))
    if not paths:
        raise ValueError("No signed-installer benchmark exists")
    path = max(paths, key=lambda p: version(p.stem))
    record = load(path)
    if record["tag"] != path.stem:
        raise ValueError("The benchmark filename and measured release differ")
    return record


def current_release(measured=None):
    """Select the latest downloadable artifact independently of the last timing study."""
    measured = measured or current_record()
    paths = list((PUBLIC / "releases").glob("v*.json"))
    if not paths:
        return measured
    path = max(paths, key=lambda p: version(p.stem))
    if version(path.stem) < version(measured["tag"]):
        return measured
    release = load(path)
    if release["tag"] != path.stem:
        raise ValueError("Release qualification filename and tag differ")
    check_daily(PUBLIC, release)
    if measured["tag"] == release["tag"] and any(
        release[k] != measured[k]
        for k in ("sha256", "source", "image", "bytes", "worker_sha256")
    ):
        raise ValueError(
            "Qualification and measurement identify different signed artifacts"
        )
    return release


def checked_record(record, reference):
    """Require an actual reference-Mac run of the shipping package and all 32 cases."""
    tag = record["tag"]
    version(tag)
    if (record["schema"], record["protocol"]) != (1, "ci-four-client-v1"):
        raise ValueError("Unsupported release measurement protocol")
    hardware = record["hardware"]
    if (
        hardware["chip"],
        hardware["gpu_cores"],
        hardware["ram_bytes"],
        hardware["arch"],
    ) != ("Apple M2 Max", 38, 96 << 30, "arm64"):
        raise ValueError("Release comparison requires the reference M2 Max")
    if (
        not re.fullmatch(r"EvonWork-[0-9A-Za-z.-]+-arm64\.dmg", record["image"])
        or type(record["bytes"]) is not int
        or record["bytes"] <= 0
    ):
        raise ValueError("Invalid measured disk image")
    for field, length in (
        ("worker_sha256", 64),
        ("sha256", 64),
        ("source", 40),
    ):
        if not re.fullmatch(rf"[0-9a-f]{{{length}}}", record[field]):
            raise ValueError(f"Invalid {field}")
    lock = load(ROOT / "src/evoninfer/data/setup-files.json")
    if record["revisions"] != {
        name: lock[name]["revision"] for name in ("MLX Q4", "DFlash2")
    }:
        raise ValueError(
            "Release weights differ from the locked target and draft"
        )
    start, end = (
        datetime.fromisoformat(record[n])
        for n in ("started_at", "completed_at")
    )
    if (
        start.tzinfo is None
        or end.tzinfo is None
        or not start < end <= datetime.now(timezone.utc) + timedelta(minutes=5)
    ):
        raise ValueError("Invalid measurement timestamps")
    pool = pool_trials(record["trials"], reference)
    if pool["wall_s"] > (end - start).total_seconds() + 1:
        raise ValueError("Trial clocks exceed the recorded measurement window")
    return pool


def edit_verification(release):
    """Describe the exact signed build's routing checks without inferring speed."""
    source = f"/assets/releases/{release['tag']}/edit-routing.json"
    report = load(PUBLIC / source[1:])
    release_surfaces.check_edit_routing(release, report)
    checked = datetime.fromisoformat(report["checked_at"])
    if checked.tzinfo is None or checked > datetime.now(
        timezone.utc
    ) + timedelta(minutes=5):
        raise ValueError("Invalid first-edit check date")
    edits = report["cases"][:2]
    return dict(
        edit_date=checked.astimezone(timezone.utc).date().isoformat(),
        edit_tag=release["tag"],
        edit_chip=report["host"]["chip"],
        edit_accepted=sum(row["speculative_accepted"] for row in edits),
        edit_tokens=sum(row["output_tokens"] for row in edits),
        edit_cases=source,
    )


def values(record, release=None):
    """Derive every shipping KPI and comparison bar from its own case ledger."""
    docs = ROOT / "docs/evidence"
    reference = load(docs / "qualified-agents.json")
    pool = checked_record(record, reference)
    tag = record["tag"]
    data = dict(
        tag=tag,
        title=tag[1:].replace("-preview.", " Preview "),
        image=record["image"],
        mib=round(record["bytes"] / (1 << 20)),
        date=datetime.fromisoformat(record["completed_at"])
        .astimezone(timezone.utc)
        .strftime("%Y-%m-%d %H:%M UTC"),
        evidence=f"/benchmarks/{tag}.json",
        clients=record["trials"][0]["clients"],
        rate=f"{pool['correct_per_minute']:.2f}",
        passed=pool["passed"],
        total=pool["requested"],
        p95=f"{pool['p95_job_s']:.2f}",
        wall=f"{pool['wall_s']:.2f}",
    )
    peers = load(docs / "macos-agent-peers.json")
    data["peer_date"] = peers["date_on_reference_host"]
    rates = [pool["correct_per_minute"]]
    for key, arm in peers["arms"].items():
        if key == "evon":
            continue
        trials = [
            dict(
                t,
                jobs=peers["workload"]["jobs_per_seed"],
                clients=peers["workload"]["clients"],
                reference_lines=peers["workload"]["reference_lines"],
            )
            for t in arm["seeds"]
        ]
        one = pool_trials(trials, reference)
        rates.append(one["correct_per_minute"])
        data.update(
            {
                key + "_rate": f"{one['correct_per_minute']:.2f}",
                key + "_passed": one["passed"],
                key + "_p95": f"{one['p95_job_s']:.2f}",
            }
        )
    catalog = load(ROOT / "website/four-client-profiles.json")
    profiles = measured_profiles(
        docs, catalog, peers, record["hardware"], reference
    )
    installers = []
    for path in sorted((PUBLIC / "benchmarks").glob("v*.json")):
        installer = record if path.stem == tag else load(path)
        if installer["revisions"] == record["revisions"]:
            installers.append(
                (
                    pool
                    if path.stem == tag
                    else checked_record(installer, reference),
                    installer["completed_at"][:10],
                    installer["tag"] + " · signed installer",
                    "/benchmarks/" + path.name,
                )
            )
    data.update(comparison_values(profiles, installers))
    data.update(latest_quality(docs, catalog))
    data["axis"] = max(
        1,
        math.ceil(
            max(
                *rates,
                float(data["comparison_rate"]),
                float(data["nano77cache_rate"]),
            )
        ),
    )
    metal = load(docs / "qwen4-m2max.json")
    trials = [
        t["single"] for t in metal["initial_trials"] if t["mode"] == "default"
    ]
    passed = sum(c["passed"] for t in trials for c in t["cases"])
    seconds = sum(t["wall_s"] for t in trials)
    data.update(
        single_date=metal["date"],
        single_rate=f"{60 * passed / seconds:.2f}",
        single_total=sum(len(t["cases"]) for t in trials),
        single_wall=f"{seconds:.2f}",
        single_decode=f"{sum(t['output_tokens'] for t in trials) / sum(t['decode_s'] for t in trials):.2f}",
    )
    data.update(historical_values(lambda name: load(docs / (name + ".json"))))
    data.update(peak_values(ROOT, PUBLIC, record))
    required = [
        ("recurrent-single-v1", *data["peak_experiment"]),
        data["quality_experiment"],
    ]
    required.extend(
        ("ci-four-v1", entry["profile"], "docs/evidence/" + entry["file"])
        for entry in catalog
    )
    four_source = data["comparison_source"]
    if four_source.startswith("/benchmarks/"):
        required.append(
            (
                "ci-four-v1",
                Path(four_source).stem,
                "website/public" + four_source,
            )
        )
    check_journal(ROOT, required)
    data.update(edit_verification(release or current_release(record)))
    release = release or record
    data["measured_tag"] = tag
    data["measured_title"] = data["title"]
    data.update(
        tag=release["tag"],
        title=release["tag"][1:].replace("-preview.", " Preview "),
        image=release["image"],
        mib=round(release["bytes"] / (1 << 20)),
    )
    data["qualification_url"] = data["evidence"]
    data["qualification_label"] = "Signed installer case records"
    if release.get("protocol") == PROTOCOL:
        ref = release["performance_reference"]
        same = release["kernel_source_sha256"] == ref["kernel_source_sha256"]
        data["qualification_url"] = "/releases/" + release["tag"] + ".json"
        status = (
            "Native kernel sources match"
            if same
            else "Native kernel sources differ from"
        )
        data["qualification_label"] = (
            f"Usability verified · {status} {ref['tag']}"
        )
    return data


def render(data, posts=None):
    """Generate one static, accessible document, including mobile and no-JS views."""
    template = (SITE / "index.html.in").read_text()
    hero = template.split('<a class="hero-result"', 1)[1].split("</a>", 1)[0]
    if (
        not hero.startswith(' href="#single"')
        or "<strong>{{ peak_rate }}</strong>" not in hero
        or not all(
            "{{ " + key + " }}" in hero
            for key in (
                "peak_passed",
                "peak_total",
                "peak_wall",
                "peak_date",
                "peak_profile",
            )
        )
        or "one client" not in hero.lower()
        or "M2 Max" not in hero
    ):
        raise ValueError(
            "The homepage headline must name the measured M2 Max peak, workload, scope, grade and date"
        )
    single = template.split('id="single"', 1)[1].split('id="prefix"', 1)[0]
    if "<h3>{{ peak_rate }}</h3>" not in single or not all(
        "{{ " + key + " }}" in single
        for key in (
            "peak_source",
            "peak_seed_rate",
            "release_single_rate",
            "release_single_passed",
            "release_single_source",
            "peak_tokens",
            "peak_decode",
            "release_single_tokens",
            "release_single_decode",
        )
    ):
        raise ValueError(
            "The recurrent panel must show the full-cohort peak, fastest seed and shipping repeat"
        )
    panel = template.split('id="mac-runtimes"', 1)[1].split(
        'id="concurrent"', 1
    )[0]
    intro, chart = panel.split('id="four-client"', 1)
    if (
        not all(
            "{{ " + key + " }}" in intro
            for key in (
                "edit_tag",
                "edit_date",
                "edit_chip",
                "edit_accepted",
                "edit_tokens",
                "edit_cases",
            )
        )
        or "Functional check only" not in intro
    ):
        raise ValueError(
            "Keep the signed first-edit check separate from measured speed"
        )
    if (
        re.findall(r"<h3>(.*?)</h3>", intro, re.S) != ["{{ peak_rate }}"]
        or not all(
            "{{ " + key + " }}" in intro
            for key in (
                "peak_profile",
                "peak_kind",
                "peak_source",
                "peak_passed",
                "peak_total",
                "peak_wall",
                "peak_date",
            )
        )
        or "one client" not in intro.lower()
    ):
        raise ValueError(
            "Mac runtimes and the homepage must lead with the same qualified single-client record"
        )
    row = template.split('data-arm="evon"', 1)[1].split(
        'data-arm="nano77cache"', 1
    )[0]
    for scope, section in (
        ("four-client chart", chart),
        ("comparison table", row),
    ):
        if not all(
            "{{ " + key + " }}" in section
            for key in (
                "comparison_rate",
                "comparison_p95",
                "comparison_passed",
                "total",
                "comparison_date",
                "comparison_profile",
            )
        ):
            raise ValueError(
                f"Missing matched four-client measurement in {scope}"
            )
    if (
        "{{ comparison_source }}" not in row
        or "{{ comparison_source }}" not in intro
        or any(
            "{{ quality_" + key + " }}" not in intro
            for key in (
                "profile",
                "date",
                "source",
                "agent_tools",
                "gsm8k",
                "aider_python",
                "long_iteration",
                "bfcl",
            )
        )
        or "{{ evidence }}" not in panel
        or not re.search(
            r'<strong>{{ comparison_rate }}</strong>\s*</div>\s*<meter[^>]*value="{{ comparison_rate }}"',
            chart,
        )
        or "<strong>{{ comparison_rate }}</strong" not in row
        or not re.search(r'<meter[^>]*value="{{ peak_rate }}"', single)
    ):
        raise ValueError(
            "Every plotted rate must match its workload, measured configuration and case record"
        )
    if template.count("<!-- product graph -->") != 1:
        raise ValueError("Homepage needs its structured product metadata")
    template = template.replace(
        "<!-- product graph -->", site_metadata.home_graph(data)
    )
    marker = "<!-- editorial sections -->"
    if template.count(marker) != 1:
        raise ValueError("Homepage needs its blog and changelog sections")
    if posts is None:
        posts = site_editorial.posts_from(ROOT / "website/posts")
    template = template.replace(marker, site_editorial.home_sections(posts))
    marker = "<!-- mac hardware matrix -->"
    if template.count(marker) != 1:
        raise ValueError("Homepage needs one Mac hardware matrix")
    template = template.replace(marker, site_mac_matrix.render(PUBLIC))
    return re.sub(
        r"{{ (\w+) }}",
        lambda m: html.escape(str(data[m[1]]), quote=True),
        template,
    )


def fetch(url):
    """Fetch only public release metadata with bounded retries, failing closed."""
    headers = {
        "User-Agent": "EvonWork-release-lint",
        "Accept": "application/vnd.github+json",
    }
    if os.getenv("GH_TOKEN") and url.startswith(REPO + "/"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=20
            ) as response:
                return response.read()
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def check_asset(record, release, source):
    """Bind the release tag, source revision, byte size and address to the measured DMG."""
    if release["tag_name"] != record["tag"] or source != record["source"]:
        raise ValueError(
            "The latest Mac release or its source revision has no matching score"
        )
    assets = {
        a["name"]: a for a in release["assets"] if a["state"] == "uploaded"
    }
    name = record["image"]
    expected = f"https://github.com/flyinweb/evoninfer/releases/download/{record['tag']}/{name}"
    a = assets.get(name, {})
    address = a.get("browser_download_url", "")
    valid_address = address == expected or (
        release["draft"]
        and re.fullmatch(
            r"https://github\.com/flyinweb/evoninfer/releases/download/untagged-[0-9a-f]+/"
            + re.escape(name),
            address,
        )
    )
    if (
        not valid_address
        or (a.get("digest"), a.get("size"))
        != ("sha256:" + record["sha256"], record["bytes"])
        or name + ".sha256" not in assets
    ):
        raise ValueError(
            "The GitHub download differs from the measured disk image"
        )


def public_mac_releases():
    """List public Mac releases, including previews GitHub's latest route omits."""
    releases = []
    for page in range(1, 101):
        batch = json.loads(fetch(f"{REPO}/releases?per_page=100&page={page}"))
        releases.extend(
            r for r in batch if not r["draft"] and TAG.fullmatch(r["tag_name"])
        )
        if len(batch) < 100:
            break
    return releases


def online(record, posts=None):
    """Validate the selected asset and dated articles against the public releases."""
    releases = public_mac_releases()
    if not releases:
        raise ValueError("No public Mac release found")
    latest = max(releases, key=lambda r: version(r["tag_name"]))
    commit = json.loads(fetch(f"{REPO}/commits/{latest['tag_name']}"))
    check_asset(record, latest, commit["sha"])
    if posts is not None:
        site_editorial.published_dates(posts, releases)
    if record.get("protocol") == PROTOCOL:
        for inputs in (record, record["performance_reference"]):
            tree = json.loads(
                fetch(f"{REPO}/git/trees/{inputs['source']}?recursive=1")
            )
            if tree["truncated"]:
                raise ValueError("The public kernel source tree is incomplete")
            fingerprint = kernel_hash(
                (obj["path"], f"{obj['mode']} {obj['type']} {obj['sha']}")
                for obj in tree["tree"]
                if obj["type"] != "tree"
            )
            if fingerprint != inputs["kernel_source_sha256"]:
                raise ValueError(
                    "Public kernel sources differ from the release receipt"
                )
    committed = datetime.fromisoformat(
        commit["commit"]["committer"]["date"].replace("Z", "+00:00")
    )
    if datetime.fromisoformat(record["started_at"]) < committed - timedelta(
        minutes=5
    ):
        raise ValueError(
            "The qualification predates the signed source revision"
        )


def check_feed(record, image=None):
    """Verify the signed official feed and enclosure for updater-enabled releases."""
    if version(record["tag"]) < version("v0.1.0-preview.2"):
        return None
    path = PUBLIC / "updates/macos-arm64.xml"
    data = path.read_bytes()
    items = ET.fromstring(data).findall("./channel/item")
    if not items:
        raise ValueError("Missing Mac update feed entry")
    item = items[0]
    build = item.findtext(f"{{{NAMESPACE}}}version", "")
    if (
        not build.isdecimal()
        or int(build) < 1
        or ("v" + RELEASE == record["tag"] and build != str(BUILD))
        or item.findtext(f"{{{NAMESPACE}}}shortVersionString")
        != record["tag"][1:]
    ):
        raise ValueError("The signed feed points to a different app version")
    if version(record["tag"]) >= version("v0.8.0"):
        notes = item.findall("description")
        if (
            len(notes) != 1
            or len(notes[0])
            or notes[0].get(f"{{{NAMESPACE}}}descriptionFormat") != "plain-text"
            or notes[0].text != release_highlights(record["tag"][1:])
        ):
            raise ValueError(
                "The signed update preview does not match the release"
            )
    asset = item.find("enclosure")
    url = f"https://github.com/flyinweb/evoninfer/releases/download/{record['tag']}/{record['image']}"
    if (
        asset is None
        or asset.get("url") != url
        or asset.get("length") != str(record["bytes"])
    ):
        raise ValueError("The update feed and website download differ")
    signature = asset.get(f"{{{NAMESPACE}}}edSignature", "")
    if not re.fullmatch(r"[A-Za-z0-9+/]{86}==", signature):
        raise ValueError("The release enclosure has no Ed25519 signature")
    subprocess.run(
        [
            "node",
            ROOT / "scripts/check_feed_signature.mjs",
            UPDATE_KEY,
            path,
            *([image, signature] if image else []),
        ],
        check=True,
    )
    return data


def main():
    """Check the source, rendered site and optionally the live release and deployment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--deployed", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    try:
        measured = current_record()
        record = current_release(measured)
        if args.tag and args.tag != record["tag"]:
            raise ValueError("Qualify the signed release before publishing")
        if args.receipt:
            receipt = load(args.receipt)
            if (
                receipt["tag"] != record["tag"]
                or receipt["installer_sha256"] != record["sha256"]
            ):
                raise ValueError(
                    "Public receipt identifies a different installer"
                )
            for key, name in receipt_files(record).items():
                if (
                    record["tag"] == "v0.1.0-preview.2"
                    and key == "recurrent_ledger_sha256"
                    and key not in receipt
                ):
                    continue
                if receipt.get(key) != sha256(PUBLIC / name):
                    raise ValueError(
                        "The public receipt checksum differs for " + name
                    )
        if args.image:
            if record.get("protocol") == PROTOCOL:
                check_daily(PUBLIC, record, root=ROOT)
            if (
                args.image.name != record["image"]
                or sha256(args.image) != record["sha256"]
            ):
                raise ValueError(
                    "The candidate image differs from the qualified installer"
                )
        feed = check_feed(record, args.image)
        data = values(measured, record)
        posts = site_editorial.posts_from(SITE / "posts")
        site_editorial.release_coverage(
            posts,
            {
                path.stem
                for lane in ("benchmarks", "releases")
                for path in (PUBLIC / lane).glob("v*.json")
            },
        )
        check_charts(ROOT)
        editorial = site_editorial.pages(ROOT, posts)
        page = render(data, posts)
        release_surfaces.local(
            ROOT, record, page, editorial[f"/blog/releases/{record['tag']}/"]
        )
        site_metadata.audit(PUBLIC, page, editorial, posts, record["tag"])
        site_editorial.sync(ROOT, posts, editorial, write=args.write)
        path = PUBLIC / "index.html"
        if args.write:
            path.write_text(page, encoding="utf-8")
        if path.read_text() != page:
            raise ValueError(
                "Website is stale. Regenerate with make site-render and commit the result"
            )
        if (
            args.online
            or args.deployed
            or os.getenv("VERCEL_ENV") == "production"
        ):
            online(record, posts)
            for entry in load(ROOT / "website/four-client-profiles.json"):
                for pointer in (entry, entry["quality"]):
                    if (
                        hashlib.sha256(fetch(source_url(pointer))).hexdigest()
                        != pointer["sha256"]
                    ):
                        raise ValueError(
                            "The public timing or quality record differs from the runtime comparison"
                        )
        if args.deployed:
            if release_surfaces.enabled(record["tag"]):
                api = "https://api.github.com/repos/" + release_surfaces.REPO
                repo = json.loads(fetch(api))
                release = json.loads(
                    fetch(api + "/releases/tags/" + record["tag"])
                )
                release_surfaces.github(
                    record,
                    repo,
                    release,
                    lambda path, ref: json.loads(
                        fetch(api + "/contents/" + path + "?ref=" + ref)
                    ),
                )
                if (
                    version(record["tag"])[3]
                    and json.loads(fetch(api + "/releases/latest"))["tag_name"]
                    != record["tag"]
                ):
                    raise ValueError(
                        "GitHub Latest does not point to the signed stable Mac release"
                    )
            base = site_editorial.ORIGIN

            expected = {
                route: body.encode() for route, body in editorial.items()
            }
            assets = {"/editorial.css", "/robots.txt", site_metadata.SOCIAL}
            if release_surfaces.enabled(record["tag"]):
                gallery = "/assets/releases/" + record["tag"] + "/"
                assets.update(
                    gallery + name
                    for name in (
                        "capture.json",
                        "usage-mobile.png",
                        *(
                            role + ".png"
                            for role in release_surfaces.layout_roles(
                                record["tag"]
                            )
                        ),
                    )
                )
            assets.update(site_mac_matrix.ASSETS)
            assets.update(
                img.get("src")
                for post in posts
                for node in post.body
                for img in node.iter("img")
            )
            expected.update(
                {
                    asset: (PUBLIC / asset.lstrip("/")).read_bytes()
                    for asset in assets
                }
            )

            def deployed_page(route):
                if fetch(base + route) != expected[route]:
                    raise ValueError("Public editorial page differs: " + route)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(deployed_page, expected))
            if record.get("protocol") == PROTOCOL:
                for name in receipt_files(record).values():
                    if fetch(base + "/" + name) != (PUBLIC / name).read_bytes():
                        raise ValueError(
                            "Production release evidence differs: " + name
                        )
            repeat_path = data["release_single_source"]
            if (
                fetch(base + repeat_path)
                != (PUBLIC / repeat_path[1:]).read_bytes()
            ):
                raise ValueError(
                    "The production single-client case ledger differs from the measured installer"
                )
            if feed and fetch(base + "/updates/macos-arm64.xml") != feed:
                raise ValueError(
                    "The production update feed differs from the qualified release"
                )
            if (
                fetch(base + "/") != page.encode()
                or fetch(base + data["evidence"])
                != (PUBLIC / data["evidence"][1:]).read_bytes()
            ):
                raise ValueError(
                    "The public website or case ledger differs from the verified release"
                )
        print(
            f"Reference M2 Max peak · {data['peak_rate']} correct recurrent jobs/min · {data['peak_passed']}/{data['peak_total']} · one client · {data['peak_date']}"
        )
        print(
            f"Mac runtime comparison · {data['comparison_rate']} correct CI jobs/min · {data['comparison_profile']} · cached nanoattention {data['nano77cache_rate']} · four clients"
        )
        print(
            f"{data['measured_tag']} recurrent repeat · {data['release_single_rate']} correct jobs/min · {data['release_single_passed']}/{data['peak_total']} · one client · {data['release_single_date']}"
        )
        print(
            f"{data['measured_tag']} CI comparison · {data['rate']} correct jobs/min · {data['passed']}/{data['total']} · {data['clients']} clients · {data['date']}"
        )

    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        ET.ParseError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"Website release lint failed: {exc}\n")


if __name__ == "__main__":
    main()
