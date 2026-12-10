"""Verify that a signed release contains an operational native updater."""

import argparse
import plistlib
import subprocess
from pathlib import Path

from desktop_updates import BUILD, FEED, PUBLIC, RELEASE


def verify(app):
    """Validate release identity, updater policy and signatures on all helper bundles."""
    contents = app / "Contents"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    expected = {
        "EvonSourceCommit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
        ).strip(),
        "CFBundleIdentifier": "app.evoninfer.studio",
        "CFBundleVersion": str(BUILD),
        "CFBundleShortVersionString": RELEASE,
        "SUFeedURL": FEED,
        "SUPublicEDKey": PUBLIC,
        "SURequireSignedFeed": True,
        "SUVerifyUpdateBeforeExtraction": True,
        "SUSignedFeedFailureExpirationInterval": 0,
        "SUEnableAutomaticChecks": True,
        "SUAutomaticallyUpdate": True,
        "SUEnableSystemProfiling": False,
    }
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "The updater configuration does not match the release channel"
        )
    framework = contents / "Frameworks/Sparkle.framework"
    root = framework / "Versions/B"
    for part in (
        framework,
        root / "Autoupdate",
        root / "Updater.app",
        root / "XPCServices/Installer.xpc",
        root / "XPCServices/Downloader.xpc",
    ):
        subprocess.run(
            [
                "codesign",
                "--verify",
                "--strict",
                "-R",
                '=anchor apple generic and certificate leaf[subject.OU] = "9G82U8LM4Y"',
                part,
            ],
            check=True,
        )
    if not (contents / "Resources/licenses/Sparkle.txt").is_file():
        raise ValueError("Missing Sparkle distribution license")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    verify(parser.parse_args().app)
