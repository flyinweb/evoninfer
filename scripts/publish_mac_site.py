"""Publish a qualified draft Mac release and deploy its measured website revision."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import release_surfaces
from release_qualification import receipt_files, sha256, version
from site_editorial import posts_from, published_dates
from site_evidence import (
    PUBLIC,
    ROOT,
    check_asset,
    current_release,
    public_mac_releases,
)

REPO = "flyinweb/evoninfer"
SCOPE = "datacloud2100"


def output(*command, stdin=None):
    """Execute one checked CLI operation without shell interpolation."""
    return subprocess.check_output(
        command, cwd=ROOT, input=stdin, text=True
    ).strip()


def gh_api(path):
    """Read metadata for this repository using the authenticated GitHub CLI."""
    return json.loads(output("gh", "api", f"repos/{REPO}/{path}"))


def wait_for_public_listing(
    tag, *, lookup=public_mac_releases, sleep=time.sleep
):
    """Wait for GitHub's paginated public feed to acknowledge the promotion."""
    target = version(tag)
    for delay in (2, 4, 8, 15, 15, 15, 15, 15, 15, 0):
        releases = lookup()
        latest = max((version(r["tag_name"]) for r in releases), default=None)
        if latest == target:
            return
        if latest is not None and latest > target:
            raise ValueError("A newer public Mac release already exists")
        if delay:
            sleep(delay)
    raise TimeoutError(f"GitHub's public release list has not reported {tag}")


def publish(tag, image, run_id, vercel, *, website_only=False):
    """Block before publication on missing evidence, draft identity or hosted verification."""
    local = [
        sys.executable,
        "scripts/site_evidence.py",
        "--tag",
        tag,
        "--image",
        str(image),
    ]
    subprocess.run(local, cwd=ROOT, check=True)
    subprocess.run(["make", "release-lint"], cwd=ROOT, check=True)
    if output(
        "git",
        "status",
        "--porcelain",
        "--",
        "website",
        "docs/performance",
        "docs/evidence",
        "scripts",
        "tests",
        ".github",
        "AGENTS.md",
        "CHANGELOG.md",
        "README.md",
        "Makefile",
    ):
        raise ValueError(
            "Commit the release qualification and website sources before publication"
        )
    record = current_release()
    commit = output("git", "rev-parse", "HEAD")
    if website_only and release_surfaces.enabled(record["tag"]):
        release_surfaces.client_synced(record["source"], commit)
    gh_api("commits/" + commit)
    release_id = output(
        "gh",
        "release",
        "view",
        tag,
        "--repo",
        REPO,
        "--json",
        "databaseId",
        "--jq",
        ".databaseId",
    )
    draft = gh_api("releases/" + release_id)
    if release_surfaces.enabled(tag):
        repo = json.loads(output("gh", "api", f"repos/{REPO}"))
        release_surfaces.github(
            record,
            repo,
            draft,
            lambda path, ref: gh_api("contents/" + path + "?ref=" + ref),
            draft=bool(draft["draft"]),
        )
    check_asset(
        record,
        draft,
        gh_api(
            "commits/" + (draft["target_commitish"] if draft["draft"] else tag)
        )["sha"],
    )
    run = gh_api(f"actions/runs/{run_id}")
    names = [
        a["name"]
        for a in gh_api(f"actions/runs/{run_id}/artifacts")["artifacts"]
        if not a["expired"]
    ]
    if (
        run["path"] != ".github/workflows/native.yml"
        or run["conclusion"] != "success"
        or run["head_sha"] != record["source"]
        or (
            not website_only
            and "notarized-disk-image-" + record["sha256"] not in names
        )
    ):
        raise ValueError(
            "No successful hosted macOS run for this exact source and signed DMG"
        )
    receipt = {
        "tag": tag,
        "website_commit": commit,
        "installer_sha256": record["sha256"],
        **{
            key: sha256(PUBLIC / name)
            for key, name in receipt_files(record).items()
        },
        "verification_run": run_id,
    }
    if website_only and draft["draft"]:
        raise ValueError(
            "Website-only publication requires an already public, qualified installer"
        )
    if draft["draft"]:
        published_dates(
            posts_from(ROOT / "website/posts"),
            [
                *public_mac_releases(),
                {
                    "tag_name": tag,
                    "published_at": datetime.now(timezone.utc).isoformat(),
                },
            ],
        )
        with tempfile.TemporaryDirectory() as directory:
            provenance = Path(directory) / "website-provenance.json"
            provenance.write_text(json.dumps(receipt, indent=2) + "\n")
            output(
                "gh",
                "release",
                "upload",
                tag,
                str(provenance),
                "--repo",
                REPO,
                "--clobber",
            )
        args = ["gh", "release", "edit", tag, "--repo", REPO, "--draft=false"]
        if not version(tag)[3]:
            args += ["--prerelease", "--latest=false"]
        else:
            args += ["--prerelease=false", "--latest"]
        output(*args)
    else:
        # A retry must publish the same website revision named in the public receipt.
        with tempfile.TemporaryDirectory() as directory:
            output(
                "gh",
                "release",
                "download",
                tag,
                "--repo",
                REPO,
                "--pattern",
                "website-provenance.json",
                "--dir",
                directory,
            )
            published = json.loads(
                (Path(directory) / "website-provenance.json").read_text()
            )
            if website_only:
                # The signed release pins its original site revision. Updated site copy
                # may add experiments while retaining the independently measured installer.
                published = dict(published, website_commit=commit)
            if (
                "recurrent_ledger_sha256" not in published
                and tag == "v0.1.0-preview.2"
            ):
                # This release predates the two-seed installer repeat.
                receipt.pop("recurrent_ledger_sha256")
            if published != receipt:
                raise ValueError(
                    "Retry from the release receipt's website commit and hosted verification run"
                )
    wait_for_public_listing(tag)
    subprocess.run([*local, "--online"], cwd=ROOT, check=True)
    spec = {
        "name": "evonwork",
        "project": "evonwork",
        "target": "production",
        "gitSource": {"type": "github", "repoId": 1489542861, "ref": commit},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json") as data:
        json.dump(spec, data)
        data.flush()
        deployment = json.loads(
            output(
                vercel,
                "api",
                "/v13/deployments",
                "--scope",
                SCOPE,
                "--method",
                "POST",
                "--input",
                data.name,
            )
        )
    print(f"Production deployment {deployment['url']}", flush=True)
    for _ in range(60):
        state = json.loads(
            output(
                vercel,
                "api",
                f"/v13/deployments/{deployment['id']}",
                "--scope",
                SCOPE,
            )
        )["readyState"]
        if state == "READY":
            break
        if state in ("ERROR", "CANCELED"):
            raise RuntimeError(f"Website deployment ended with state {state}")
        time.sleep(5)
    for _ in range(6):
        if subprocess.run([*local, "--deployed"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)
    raise RuntimeError(
        "Public release data did not appear on the production alias"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--run-id", required=True, type=int)
    p.add_argument("--vercel", default="vercel")
    p.add_argument(
        "--website-only",
        action="store_true",
        help="Deploy revised evidence or copy for an already published installer",
    )
    a = p.parse_args()
    publish(a.tag, a.image, a.run_id, a.vercel, website_only=a.website_only)
