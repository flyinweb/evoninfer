"""Sign nested macOS executables, refresh engine integrity and notarize a DMG."""

import hashlib
import json
import plistlib
import re
import subprocess

from bundle_work_plugins import signed_helper

MACH_HEADERS = {
    bytes.fromhex(magic)
    for magic in (
        "feedface",
        "feedfacf",
        "cefaedfe",
        "cffaedfe",
        "cafebabe",
        "bebafeca",
        "cafebabf",
        "bfbafeca",
    )
}


def select_identity(selector):
    """Find one usable Developer ID Application identity in the signing keychain."""
    data = subprocess.check_output(
        ["/usr/bin/security", "find-identity", "-v", "-p", "codesigning"],
        text=True,
    )
    choices = re.findall(
        r'^\s*\d+\) ([0-9A-Fa-f]{40}) "(Developer ID Application: [^"]+)"\s*$',
        data,
        re.M,
    )
    matches = [
        sha
        for sha, name in choices
        if selector == "auto"
        or selector == name
        or selector.upper() == sha.upper()
    ]
    if len(matches) != 1:
        raise ValueError(
            "Select one usable Developer ID Application identity by certificate hash or full name"
        )
    return matches[0]


def refresh_engine_manifest(engine):
    """Rehash listed files whose signatures changed before sealing the app."""
    manifest = engine / "SHA256SUMS"
    rows = []
    for line in manifest.read_text().splitlines():
        _, name = line.split("  ", 1)
        path = (engine / name).resolve()
        if not path.is_relative_to(engine.resolve()) or not path.is_file():
            raise ValueError("Invalid packaged engine manifest entry")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append(f"{digest}  {name}")
    manifest.write_text("\n".join(rows) + "\n")


def sign_app(app, identity, stage, run):
    """Sign executable code inside out and exercise the sealed Python host."""
    contents = app / "Contents"
    jit = stage / "v8-entitlements.plist"
    jit.write_bytes(plistlib.dumps({"com.apple.security.cs.allow-jit": True}))
    sign = [
        "/usr/bin/codesign",
        "--force",
        "--options",
        "runtime",
        "--timestamp",
        "--sign",
        identity,
    ]
    framework = contents / "Frameworks/Sparkle.framework"
    if framework.exists():
        version = framework / "Versions/B"
        for nested in [
            *sorted((version / "XPCServices").glob("*.xpc")),
            version / "Autoupdate",
            version / "Updater.app",
            framework,
        ]:
            run([*sign, nested])
    helper = signed_helper(contents / "Resources/harness/node/node_modules")
    run([*sign, helper])
    for path in sorted(contents.rglob("*")):
        if framework in path.parents or helper in path.parents:
            continue
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as stream:
            magic = stream.read(4)
        if magic in MACH_HEADERS:
            extra = (
                ["--entitlements", jit]
                if path
                in (
                    contents / "Resources/harness/bin/node",
                    contents
                    / "Resources/harness/node/node_modules/@evoninfer/work-browser/bin/lightpanda",
                )
                else []
            )
            run([*sign, *extra, path])
    from stage_metal_reader import seal_reader

    seal_reader(contents / "Resources/local-engine/libexec/llama")
    refresh_engine_manifest(contents / "Resources/local-engine")
    run([*sign, app])
    run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app])
    # Library validation checks the one-file host's embedded dylibs at startup.
    run([contents / "Resources/evoninfer-client-host", "selftest"])


def notarize(image, identity, profile, run, keychain=None):
    """Submit the signed image and require an accepted, stapled distribution."""
    run(["/usr/bin/codesign", "--timestamp", "--sign", identity, image])
    result = json.loads(
        subprocess.check_output(
            [
                "xcrun",
                "notarytool",
                "submit",
                str(image),
                "--keychain-profile",
                profile,
                *(["--keychain", str(keychain)] if keychain else []),
                "--wait",
                "--output-format",
                "json",
            ],
            text=True,
        )
    )
    if result.get("status") != "Accepted":
        raise ValueError(
            f"Apple notarization status {result.get('status')}, submission {result.get('id')}"
        )
    run(["xcrun", "stapler", "staple", image])
    run(["xcrun", "stapler", "validate", image])
    run(
        [
            "/usr/sbin/spctl",
            "--assess",
            "--type",
            "open",
            "--context",
            "context:primary-signature",
            image,
        ]
    )
    return result["id"]
