"""Package Sparkle and sign the public appcast using its dedicated Keychain key."""

import argparse
import os
import plistlib
import shutil
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from email.utils import formatdate
from pathlib import Path

from desktop_download import verified_download

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2.10.1"
CHECKSUM = "1a856d2a9edb8e628de88121d7be04cf0e2167f8641650b78fca00b14244cf27"
FEED = "https://evonwork.vercel.app/updates/macos-arm64.xml"
ACCOUNT = "evonwork-updates"
PUBLIC = "sjNI2vWM6UUHFN2N3YTiENgDGp7yF9C+jhPMiEavQlA="
RELEASE = "0.1.0-preview.2"
BUILD = 2
NAMESPACE = "http://www.andymatuschak.org/xml-namespaces/sparkle"


def sdk(work):
    """Extract the pinned, hash-checked SDK for each distribution build."""
    name = f"Sparkle-{VERSION}.tar.xz"
    archive = verified_download(
        work,
        name,
        f"https://github.com/sparkle-project/Sparkle/releases/download/{VERSION}/{name}",
        CHECKSUM,
    )
    with tarfile.open(archive) as tar:
        directory = Path(tempfile.mkdtemp(prefix="sparkle-sdk-", dir=work))
        try:
            tar.extractall(directory, filter="data")
        except BaseException:
            shutil.rmtree(directory)
            raise
    return directory


def configure(app, kit, run):
    """Add public trust material and the complete signed-update runtime."""
    contents = app / "Contents"
    info = contents / "Info.plist"
    config = plistlib.loads(info.read_bytes())
    config.update(
        EvonSourceCommit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        CFBundleVersion=str(BUILD),
        CFBundleShortVersionString=RELEASE,
        LSMinimumSystemVersion="15.0",
        SUFeedURL=FEED,
        SUPublicEDKey=PUBLIC,
        SURequireSignedFeed=True,
        SUVerifyUpdateBeforeExtraction=True,
        SUSignedFeedFailureExpirationInterval=0,
        SUEnableAutomaticChecks=True,
        SUAutomaticallyUpdate=True,
        SUScheduledCheckInterval=86400,
        SUEnableSystemProfiling=False,
    )
    info.write_bytes(plistlib.dumps(config))
    (contents / "Frameworks").mkdir(exist_ok=True)
    run(
        [
            "/usr/bin/ditto",
            kit / "Sparkle.framework",
            contents / "Frameworks/Sparkle.framework",
        ]
    )
    shutil.copyfile(
        kit / "LICENSE", contents / "Resources/licenses/Sparkle.txt"
    )


def signing_command(tool_dir):
    """Select the Sparkle Keychain identity or an operator-provisioned signing file."""
    key_file = os.environ.get("EVONWORK_SPARKLE_KEY_FILE")
    return (
        [tool_dir / "sign_update", "--ed-key-file", key_file]
        if key_file
        else [tool_dir / "sign_update", "--account", ACCOUNT]
    )


def generate(image, tool_dir, output):
    """Sign the final stapled DMG and feed, then verify both before replacing the feed."""
    if image.name != f"EvonWork-{RELEASE}-arm64.dmg":
        raise ValueError("Unexpected release image name")
    key = subprocess.check_output(
        [tool_dir / "generate_keys", "--account", ACCOUNT, "-p"], text=True
    ).strip()
    if key != PUBLIC:
        raise ValueError("The release key does not match the client trust root")
    subprocess.run(["xcrun", "stapler", "validate", image], check=True)
    signer = signing_command(tool_dir)
    signature = subprocess.check_output(
        [*signer, "-p", image], text=True
    ).strip()
    subprocess.run([*signer, "--verify", image, signature], check=True)
    ET.register_namespace("sparkle", NAMESPACE)
    channel = ET.Element("rss", version="2.0")
    body = ET.SubElement(channel, "channel")
    for k, v in (
        ("title", "EvonWork for Apple silicon"),
        ("link", "https://evonwork.vercel.app/"),
        ("description", "Signed EvonWork updates for macOS."),
    ):
        ET.SubElement(body, k).text = v
    item = ET.SubElement(body, "item")
    for k, v in (
        ("title", f"EvonWork {RELEASE}"),
        ("pubDate", formatdate(usegmt=True)),
        ("version", str(BUILD)),
        ("shortVersionString", RELEASE),
        ("minimumSystemVersion", "15.0"),
    ):
        ET.SubElement(
            item, k if k in ("title", "pubDate") else f"{{{NAMESPACE}}}{k}"
        ).text = v
    ET.SubElement(
        item,
        "enclosure",
        url=f"https://github.com/flyinweb/evoninfer/releases/download/v{RELEASE}/{image.name}",
        length=str(image.stat().st_size),
        type="application/octet-stream",
        attrib={f"{{{NAMESPACE}}}edSignature": signature},
    )
    ET.indent(channel)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "appcast.xml"
        ET.ElementTree(channel).write(
            path, encoding="utf-8", xml_declaration=True
        )
        subprocess.run([*signer, path], check=True)
        subprocess.run([*signer, "--verify", path], check=True)
        os.replace(path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "website/public/updates/macos-arm64.xml",
    )
    args = parser.parse_args()
    kit = sdk(ROOT / ".build/desktop")
    try:
        generate(args.image, kit / "bin", args.output)
    finally:
        shutil.rmtree(kit)
