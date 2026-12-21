"""Conversation data must never silently fall back to a different drive."""

from pathlib import Path

import pytest

from evoninfer import chat_storage, setup_runtime


def test_local_libraries_encryption_and_restore(system, tmp_path, monkeypatch):
    bot = system.studio.bot
    saved = chat_storage.harness_home(bot)
    saved.mkdir(mode=0o700, parents=True)
    (saved / "marker").write_text("default")
    target = tmp_path / "Chats"
    target.mkdir()
    monkeypatch.setattr(setup_runtime, "choose_folder", lambda: str(target))
    monkeypatch.setattr(chat_storage, "volume", lambda folder: False)
    with pytest.raises(ValueError, match="FileVault"):
        chat_storage.configure(bot, "choose", encrypted=True)
    assert not list(target.iterdir())
    monkeypatch.setattr(chat_storage, "volume", lambda folder: True)
    data = chat_storage.configure(bot, "choose", encrypted=True)
    assert data["selected"] and data["active"] == ""
    path = Path(data["items"][-1]["path"])
    home = chat_storage.harness_home(bot)
    assert home.parent == bot.root
    assert (home / "sessions").resolve() == path / "sessions"
    (home / "sessions/thread").write_text("hello")
    monkeypatch.setattr(chat_storage, "volume", lambda folder: None)
    with pytest.raises(ValueError, match="confirm disk encryption"):
        chat_storage.harness_home(bot)
    chat_storage.configure(bot, "select", key="")
    assert (chat_storage.harness_home(bot) / "marker").read_text() == "default"
    assert (path / "sessions/thread").read_text() == "hello"
    with pytest.raises(ValueError, match="known"):
        chat_storage.configure(bot, "select", key="../../")
    (path / "sessions").chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        chat_storage.configure(bot, "select", key=data["selected"])
