"""Local, opt-in conversation libraries. Keep executable plugins in the app state."""

import os
import plistlib
import stat
import subprocess
import sys
import uuid
from pathlib import Path


def volume(path):
    """Use the actual data device, including on APFS firmlinked home folders."""
    if sys.platform != "darwin":
        return None
    try:
        device = (
            subprocess.check_output(
                ["/bin/df", "-P", str(path)],
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
            .splitlines()[-1]
            .split()[0]
            .decode()
        )
        if not device.startswith("/dev/disk"):
            return None
        info = plistlib.loads(
            subprocess.check_output(
                ["/usr/sbin/diskutil", "info", "-plist", device],
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
        )
        return bool(
            info.get("FileVault") or info.get("EncryptionThisVolumeProper")
        )
    except (
        OSError,
        ValueError,
        IndexError,
        subprocess.SubprocessError,
        plistlib.InvalidFileException,
    ):
        return None


def check(path, encrypted):
    """Refuse missing, replaced or public directories before reopening."""
    for item in (path, path / "sessions", path / "storages"):
        try:
            st = item.lstat()
        except OSError:
            raise ValueError(
                "Reconnect your chat drive or select another library in Chat storage."
            ) from None
        if (
            not stat.S_ISDIR(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
        ):
            raise ValueError(
                "The chat library must be a private directory owned by you."
            )
    if encrypted and volume(path) is not True:
        raise ValueError(
            "Could not confirm disk encryption. Unlock your encrypted volume or change Chat storage."
        )


def configure(bot, action="status", *, encrypted=False, key=None):
    """Select a fresh folder via the host picker. Never load plugins from it."""
    from evoninfer.setup_runtime import choose_folder

    libraries = bot.store.setting("work_libraries", [])
    selected = bot.store.setting("work_library", "")
    if action == "choose":
        if type(encrypted) is not bool:
            raise ValueError("Choose whether to require disk encryption.")
        folder = choose_folder()
        if folder:
            parent = Path(folder).resolve(strict=True)
            if (
                parent.is_relative_to(bot.root.resolve())
                or len(libraries) >= 32
            ):
                raise ValueError(
                    "Choose a separate chat location. Up to 32 libraries are supported."
                )
            if volume(parent) is None:
                raise ValueError(
                    "Choose a local Mac volume that can be verified."
                )
            if encrypted and not volume(parent):
                raise ValueError(
                    "Choose a FileVault or encrypted APFS volume. Nothing was moved."
                )
            selected = uuid.uuid4().hex
            path = parent / ("EvonWork Chats " + selected[:8])
            path.mkdir(mode=0o700)
            for name in ("sessions", "storages"):
                (path / name).mkdir(mode=0o700)
            check(path, encrypted)
            libraries.append(
                dict(id=selected, path=str(path), encrypted=encrypted)
            )
            bot.store.set("work_libraries", libraries)
            bot.store.set("work_library", selected)
    elif action == "select":
        if key:
            item = next((x for x in libraries if x["id"] == key), None)
            if not item:
                raise ValueError("Choose a known chat library.")
            check(Path(item["path"]), item["encrypted"])
        elif key != "":
            raise ValueError("Choose a chat library.")
        selected = key
        bot.store.set("work_library", key)
    elif action != "status":
        raise ValueError("Unknown chat storage option.")
    default = dict(id="", path=str(bot.root / "harness"), encrypted=False)
    current = next((x for x in libraries if x["id"] == selected), default)
    return dict(
        items=[default, *libraries],
        selected=selected,
        protected=volume(
            Path(current["path"]) if selected else bot.store.path.parent
        ),
        active=bot.active_library,
        mac=sys.platform == "darwin",
    )


def harness_home(bot):
    """Keep libraries isolated, including their workspace registries."""
    key = bot.store.setting("work_library", "")
    if not key:
        bot.active_library = ""
        return bot.root / "harness"
    entry = next(
        (x for x in bot.store.setting("work_libraries", []) if x["id"] == key),
        None,
    )
    if not entry:
        raise ValueError("Choose a library in Chat storage.")
    path = Path(entry["path"])
    check(path, entry["encrypted"])
    home = bot.root / ("harness-" + uuid.UUID(key).hex)
    home.mkdir(mode=0o700, exist_ok=True)
    for name in ("sessions", "storages"):
        link = home / name
        if not link.is_symlink():
            link.symlink_to(path / name, target_is_directory=True)
        if link.resolve(strict=True) != path / name:
            raise ValueError(
                "The chat library location changed. Check Chat storage."
            )
    bot.active_library = key
    return home
