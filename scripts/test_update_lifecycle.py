"""Exercise signed background updates on disposable app copies, including unhappy paths."""

import argparse
import functools
import http.server
import os
import plistlib
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

from desktop_updates import BUILD, ROOT, sdk, signing_command


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    """Serve only the private, loopback-local test feed and image."""

    def log_message(self, *args):
        pass


def exercise(directory, kit, app, image, feed, identity, mode):
    """Exercise the same updater delegate as the release and inspect the installed bundle."""
    root = directory / mode
    root.mkdir()
    web = root / "www"
    web.mkdir()
    old = root / "EvonWork.app"
    contents = old / "Contents"
    binary = contents / "MacOS/update-test"
    binary.parent.mkdir(parents=True)
    framework = contents / "Frameworks/Sparkle.framework"
    framework.parent.mkdir()
    subprocess.run(
        ["ditto", app / "Contents/Frameworks/Sparkle.framework", framework],
        check=True,
    )
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-fobjc-arc",
            "-framework",
            "AppKit",
            "-framework",
            "UserNotifications",
            "-F",
            kit,
            ROOT / "desktop/tests/update_lifecycle.m",
            "-o",
            binary,
        ],
        check=True,
    )
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    info.update(
        CFBundleExecutable=binary.name,
        CFBundleShortVersionString="0.0.1",
        CFBundleVersion=str(BUILD - 1),
        SUDefaultsDomain="app.evoninfer.test." + uuid.uuid4().hex,
    )
    url_server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(web))
    )
    with url_server:
        address = f"http://127.0.0.1:{url_server.server_port}/"
        info["SUFeedURL"] = address + "appcast.xml"
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
        subprocess.run(
            [
                "codesign",
                "--force",
                "--options",
                "runtime",
                "--timestamp=none",
                "--sign",
                identity,
                old,
            ],
            check=True,
        )
        tree = ET.parse(feed)
        tree.find("./channel/item/enclosure").set("url", address + image.name)
        local_feed = web / "appcast.xml"
        tree.write(local_feed, encoding="utf-8", xml_declaration=True)
        subprocess.run(
            [*signing_command(kit / "bin"), local_feed],
            check=True,
        )
        if mode == "bad-feed":
            local_feed.write_bytes(
                local_feed.read_bytes().replace(
                    b"for Apple silicon", b"for other silicon", 1
                )
            )
        if mode == "bad-image":
            with (web / image.name).open("wb") as output:
                output.truncate(image.stat().st_size)
        else:
            (web / image.name).symlink_to(image)
        thread = None
        if mode != "offline":
            thread = threading.Thread(
                target=url_server.serve_forever, daemon=True
            )
            thread.start()
        else:
            url_server.server_close()
        try:
            with (root / "driver.log").open("wb") as log:
                proc = subprocess.Popen(
                    [binary, root], stdout=log, stderr=subprocess.STDOUT
                )
                try:
                    end = time.monotonic() + 100
                    result = root / "result"
                    while (
                        not result.exists()
                        and time.monotonic() < end
                        and proc.poll() is None
                    ):
                        time.sleep(0.2)
                    status = (
                        result.read_text()
                        if result.exists()
                        else "no updater result"
                    )
                    if proc.poll() is not None or (
                        status != "staged"
                        if mode == "valid"
                        else not status.startswith("error ")
                    ):
                        raise RuntimeError(
                            f"{mode}: {status[:250]} (exit {proc.poll()})"
                        )
                    time.sleep(1)
                    if proc.poll() is not None or plistlib.loads(
                        (contents / "Info.plist").read_bytes()
                    )["CFBundleVersion"] != str(BUILD - 1):
                        raise RuntimeError(
                            "A running app was replaced before normal quit"
                        )
                    (root / "quit").touch()
                    proc.wait(timeout=15)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            if mode == "valid":
                end = time.monotonic() + 55
                while time.monotonic() < end:
                    if (contents / "Info.plist").is_file() and plistlib.loads(
                        (contents / "Info.plist").read_bytes()
                    )["CFBundleVersion"] == str(BUILD):
                        break
                    time.sleep(0.25)
                else:
                    raise RuntimeError(
                        "The staged installer did not replace the fixture on quit"
                    )
                subprocess.run(
                    ["codesign", "--verify", "--deep", "--strict", old],
                    check=True,
                )
            elif not binary.exists() or plistlib.loads(
                (contents / "Info.plist").read_bytes()
            )["CFBundleVersion"] != str(BUILD - 1):
                raise RuntimeError(
                    "A failed update replaced the installed build"
                )
            print(f"{mode}: {status[:100]}; normal quit verified", flush=True)
        finally:
            if thread:
                url_server.shutdown()
                thread.join()
            subprocess.run(
                ["defaults", "delete", info["SUDefaultsDomain"]],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def main():
    """Run on the signing Mac without touching an installed EvonWork application."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("app", "image", "feed"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--identity", required=True)
    p.add_argument(
        "--mode",
        action="append",
        choices=["valid", "bad-image", "bad-feed", "offline"],
    )
    args = p.parse_args()
    kit = sdk(ROOT / ".build/desktop")
    try:
        directory = Path.home() / "Applications"
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".evon-update-test-", dir=directory
        ) as temp:
            os.chmod(temp, 0o700)
            for mode in args.mode or [
                "valid",
                "bad-image",
                "bad-feed",
                "offline",
            ]:
                exercise(
                    Path(temp),
                    kit,
                    args.app.resolve(),
                    args.image.resolve(),
                    args.feed.resolve(),
                    args.identity,
                    mode,
                )
    finally:
        shutil.rmtree(kit)


if __name__ == "__main__":
    main()
