"""Pair a tagged client checkout with the website recorded after signing."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from release_qualification import TAG
from release_surfaces import ROOT, client_synced

SURFACES = ("website", "README.md", "CHANGELOG.md")


def restore(tag, receipt):
    """Restore only verified publication files in a disposable tag checkout."""
    proof = json.loads(receipt.read_bytes())
    revision = proof.get("website_commit", "")
    if (
        not TAG.fullmatch(tag)
        or proof.get("tag") != tag
        or not re.fullmatch("[0-9a-f]{40}", revision)
    ):
        raise ValueError("Invalid release tag or website revision")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    source = git("rev-parse", "HEAD").decode().strip()
    if git("status", "--porcelain", "--", *SURFACES):
        raise ValueError("Refusing to replace modified publication files")
    git("fetch", "--no-tags", "--depth=1", "origin", revision)
    client_synced(source, revision)
    raw = git("show", f"{revision}:website/public/releases/{tag}.json")
    record = json.loads(raw)
    if (
        record.get("source") != source
        or record.get("tag") != tag
        or not re.fullmatch("[0-9a-f]{64}", record.get("sha256", ""))
        or record["sha256"] != proof.get("installer_sha256")
        or hashlib.sha256(raw).hexdigest() != proof.get("qualification_sha256")
    ):
        raise ValueError("The release receipt does not match the tagged client")
    git(
        "restore",
        "--source",
        revision,
        "--staged",
        "--worktree",
        "--",
        *SURFACES,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/site_evidence.py",
            "--tag",
            tag,
            "--receipt",
            receipt,
        ],
        cwd=ROOT,
        check=True,
    )


def main():
    """Allow for the public release listing to appear just after the tag push."""
    tag = os.environ.get("GITHUB_REF_NAME", "")
    if os.environ.get("GITHUB_REF_TYPE") != "tag" or not TAG.fullmatch(tag):
        return
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError(
            "Only run this step in a disposable GitHub Actions checkout"
        )
    with tempfile.TemporaryDirectory() as folder:
        receipt = Path(folder) / "website-provenance.json"
        for wait in (0, 2, 5, 10, 20):
            time.sleep(wait)
            result = subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    tag,
                    "--repo",
                    os.environ["GITHUB_REPOSITORY"],
                    "--pattern",
                    receipt.name,
                    "--output",
                    "-",
                ],
                capture_output=True,
            )
            if result.returncode == 0:
                receipt.write_bytes(result.stdout)
                restore(tag, receipt)
                return
        raise RuntimeError(f"No public website receipt for {tag}")


if __name__ == "__main__":
    main()
