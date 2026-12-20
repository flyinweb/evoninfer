"""Keep the signed announcement self-contained and bounded."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


@pytest.fixture
def updates(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import desktop_updates

    return desktop_updates


def test_signed_feed_notes_are_plain_text(updates):
    item = ET.Element("item")
    updates.add_highlights(item, "0.8.0")
    note = ET.fromstring(ET.tostring(item)).find("description")
    assert note.get(f"{{{updates.NAMESPACE}}}descriptionFormat") == "plain-text"
    assert note.text == updates.release_highlights("0.8.0")


@pytest.mark.parametrize(
    "notes",
    [
        None,
        "Heading",
        "Heading\nFirst\nFirst",
        "Heading\n<script>\nSecond",
        "A" * 45 + "\nFirst\nSecond",
        "Heading\nFirst\n" + "a" * 151,
        "Heading\nFirst\n\nSecond",
    ],
)
def test_missing_or_unreadable_preview_blocks_signing(
    updates, tmp_path, monkeypatch, notes
):
    monkeypatch.setattr(updates, "ROOT", tmp_path)
    path = tmp_path / "desktop/updates/0.8.0.txt"
    path.parent.mkdir(parents=True)
    if notes is not None:
        path.write_text(notes)
    with pytest.raises(ValueError):
        updates.release_highlights("0.8.0")
