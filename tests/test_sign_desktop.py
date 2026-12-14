"""Verify release signing boundaries without requiring a maintainer's credentials."""

import hashlib
import io
import json
import plistlib
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def signing(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import sign_desktop

    return sign_desktop


def test_select_one_developer_id_application(signing, monkeypatch):
    first, second = "A" * 40, "B" * 40
    identities = f'  1) {first} "Developer ID Application: Team (123)"\n 2) {second} "Apple Development: Team"\n'
    monkeypatch.setattr(
        signing.subprocess, "check_output", lambda *a, **k: identities
    )
    assert signing.select_identity("auto") == first
    assert signing.select_identity(first.lower()) == first
    with pytest.raises(ValueError):
        signing.select_identity(second)
    identities += f'  3) {second} "Developer ID Application: Team B (222)"\n'
    with pytest.raises(ValueError):
        signing.select_identity("auto")


def test_inside_out_signing_scopes_jit_and_refreshes_updated_binary(
    signing, tmp_path, monkeypatch
):
    app = tmp_path / "EvonWork.app"
    resources = app / "Contents/Resources"
    engine = resources / "local-engine"
    (engine / "bin").mkdir(parents=True)
    native = engine / "bin/nano"
    native.write_bytes(bytes.fromhex("cffaedfe") + b"native")
    host = resources / "evoninfer-client-host"
    host.write_bytes(native.read_bytes())
    jit = resources / "harness/bin/node"
    jit.parent.mkdir(parents=True)
    jit.write_bytes(native.read_bytes())
    manifest = engine / "SHA256SUMS"
    manifest.write_text("0" * 64 + "  bin/nano\n")
    browser = (
        resources
        / "harness/node/node_modules/@evoninfer/work-browser/bin/lightpanda"
    )
    browser.parent.mkdir(parents=True)
    browser.write_bytes(native.read_bytes())
    helper = resources / "harness/node/node_modules/native/Computer Use.app"
    helper.mkdir(parents=True)
    original = helper / "native-helper"
    original.write_bytes(native.read_bytes())
    monkeypatch.setattr(signing, "signed_helper", lambda modules: helper)
    calls = []

    def run(args):
        calls.append(args)
        if args[-1] == native:
            native.write_bytes(native.read_bytes() + b"signed")
        if args[-1] == app and "--sign" in args:
            assert (
                hashlib.sha256(native.read_bytes()).hexdigest()
                in manifest.read_text()
            )

    signing.sign_app(app, "team", tmp_path, run)
    assert not any(command[-1] == original for command in calls)
    with_entitlements = [cmd for cmd in calls if "--entitlements" in cmd]
    assert {command[-1] for command in with_entitlements} == {jit, browser}
    assert plistlib.loads(
        (tmp_path / "v8-entitlements.plist").read_bytes()
    ) == {"com.apple.security.cs.allow-jit": True}
    assert calls[-2:] == [
        ["/usr/bin/codesign", "--verify", "--deep", "--strict", app],
        [host, "selftest"],
    ]


def test_rejected_image_cannot_be_stapled_or_released(
    signing, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        signing.subprocess,
        "check_output",
        lambda *a, **k: json.dumps({"status": "Invalid", "id": "submission"}),
    )
    commands = []
    with pytest.raises(ValueError, match="Invalid"):
        signing.notarize(tmp_path / "x.dmg", "team", "profile", commands.append)
    assert len(commands) == 1 and commands[0][0].endswith("codesign")


@pytest.mark.parametrize(
    "entry_name,symlink",
    [("package/../outside", False), ("package/link", True)],
)
def test_locked_work_plugin_extraction_rejects_unsafe_archive_entries(
    signing, tmp_path, monkeypatch, entry_name, symlink
):
    import bundle_work_plugins

    archive = tmp_path / "fixture.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        entry = tarfile.TarInfo(entry_name)
        if symlink:
            entry.type = tarfile.SYMTYPE
            entry.linkname = "../outside"
        else:
            entry.size = 1
        tar.addfile(entry, io.BytesIO(b"x"))
    monkeypatch.setattr(
        bundle_work_plugins, "verified_download", lambda *args: archive
    )
    with pytest.raises(ValueError, match="Unexpected entry"):
        bundle_work_plugins.extract_package(
            tmp_path, "sample", "1", "sha", "package", tmp_path / "stage"
        )
    assert not (tmp_path / "outside").exists()
