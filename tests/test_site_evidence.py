"""Publishing fails closed when a release, raw case, source or public claim changes."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_evidence as gate  # noqa: E402


def public_release(record):
    filename = record["image"]
    return {
        "tag_name": record["tag"],
        "draft": False,
        "assets": [
            {
                "name": filename,
                "size": record["bytes"],
                "digest": "sha256:" + record["sha256"],
                "state": "uploaded",
                "browser_download_url": f"https://github.com/flyinweb/evoninfer/releases/download/{record['tag']}/{filename}",
            },
            {"name": filename + ".sha256", "state": "uploaded"},
        ],
    }


@pytest.mark.parametrize(
    "mutation",
    ["seed", "duplicate", "missing", "grade", "weight", "clock", "hardware"],
)
def test_changed_workload_cannot_be_published(mutation):
    record = gate.current_record()
    first = record["trials"][0]
    if mutation == "seed":
        first["seed"] += 1
    elif mutation == "duplicate":
        first["cases"][1] = first["cases"][0]
    elif mutation == "missing":
        record["trials"].pop()
    elif mutation == "grade":
        first["cases"][0]["passed"] = "yes"
    elif mutation == "weight":
        record["revisions"]["DFlash2"] = "different"
    elif mutation == "clock":
        first["wall_s"] = float("nan")
    else:
        record["hardware"]["ram_bytes"] //= 2
    with pytest.raises(ValueError):
        gate.values(record)


@pytest.mark.parametrize(
    "field", ["tag", "asset", "size", "digest", "source", "url"]
)
def test_wrong_release_fails_publication(field):
    record = gate.current_record()
    release = public_release(record)
    source = record["source"]
    a = release["assets"][0]
    if field == "source":
        source = "f" * 40
    if field == "tag":
        release["tag_name"] = "v99.0.0"
    if field == "asset":
        release["assets"].pop(0)
    if field == "size":
        a["size"] += 1
    if field == "digest":
        a["digest"] = "sha256:" + "0" * 64
    if field == "url":
        a["browser_download_url"] = "https://example.org/file"
    with pytest.raises(ValueError):
        gate.check_asset(record, release, source)


def test_even_a_higher_preview_without_a_dmg_blocks_the_old_score(monkeypatch):
    record = gate.current_record()
    stable = public_release(record)
    new = copy.deepcopy(stable)
    new.update(tag_name="v100.0.0-preview.10", assets=[], prerelease=True)
    monkeypatch.setattr(
        gate,
        "fetch",
        lambda url: json.dumps(
            {"sha": record["source"]} if "/commits/" in url else [stable, new]
        ).encode(),
    )
    with pytest.raises(ValueError):
        gate.online(record)


def test_headline_cannot_be_switched_to_an_experimental_binding(
    monkeypatch, tmp_path
):
    template = (gate.SITE / "index.html.in").read_text()
    (tmp_path / "index.html.in").write_text(
        template.replace(
            "<strong>{{ rate }}</strong>",
            "<strong>{{ single_rate }}</strong>",
            1,
        )
    )
    monkeypatch.setattr(gate, "SITE", tmp_path)
    with pytest.raises(ValueError, match="headline"):
        gate.render(gate.values(gate.current_record()))


@pytest.mark.parametrize(
    "old,wrong",
    [
        ("<h3>{{ rate }}</h3>", "<h3>45.00</h3>"),
        ('value="{{ rate }}"', 'value="{{ single_rate }}"'),
        (
            '<strong>{{ rate }}</strong\n                  ><span class="mobile-unit"',
            '<strong>45.00</strong\n                  ><span class="mobile-unit"',
        ),
    ],
)
def test_drift_in_each_surface_blocks_release(
    monkeypatch, tmp_path, old, wrong
):
    template = (gate.SITE / "index.html.in").read_text()
    assert old in template
    (tmp_path / "index.html.in").write_text(template.replace(old, wrong, 1))
    monkeypatch.setattr(gate, "SITE", tmp_path)
    with pytest.raises(ValueError):
        gate.render(gate.values(gate.current_record()))


def test_only_unpublished_drafts_can_use_github_temporary_asset_address():
    record = gate.current_record()
    release = public_release(record)
    a = release["assets"][0]
    a["browser_download_url"] = a["browser_download_url"].replace(
        "/" + record["tag"] + "/", "/untagged-0ad7/"
    )
    with pytest.raises(ValueError):
        gate.check_asset(record, release, record["source"])
    release["draft"] = True
    gate.check_asset(record, release, record["source"])
