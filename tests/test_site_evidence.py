"""Publishing fails closed when a release, raw case, source or public claim changes."""

import copy
import hashlib
import json
import sys
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_evidence as gate  # noqa: E402


@pytest.mark.parametrize("recovers", [True, False])
def test_truncated_public_evidence_is_retried(monkeypatch, recovers):
    open_url = MagicMock()
    interrupted = IncompleteRead(b"part", 4)
    open_url.return_value.__enter__.return_value.read.side_effect = (
        [interrupted, b"complete"] if recovers else [interrupted] * 3
    )
    monkeypatch.setattr(gate.urllib.request, "urlopen", open_url)
    delays = []
    monkeypatch.setattr(gate.time, "sleep", delays.append)

    if recovers:
        assert gate.fetch("https://example.com/evidence") == b"complete"
        assert delays == [1]
    else:
        with pytest.raises(IncompleteRead):
            gate.fetch("https://example.com/evidence")
        assert delays == [1, 2]
    assert open_url.call_count == len(delays) + 1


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


def test_site_requires_engineering_review_for_both_workloads(monkeypatch):
    record = gate.current_record()
    selected = gate.peak_values(gate.ROOT, gate.PUBLIC, record)[
        "peak_experiment"
    ]
    profiles = gate.load(gate.ROOT / "website/four-client-profiles.json")

    def missing(root, required):
        assert ("recurrent-single-v1", *selected) in required
        latest = max(profiles, key=lambda row: row["recorded_at"])
        quality = latest["quality"]
        assert (
            quality["workload"],
            latest["profile"],
            "docs/evidence/" + quality["file"],
        ) in required
        for entry in profiles:
            assert (
                "ci-four-v1",
                entry["profile"],
                "docs/evidence/" + entry["file"],
            ) in required
        raise ValueError("Missing reviewed performance experiment")

    monkeypatch.setattr(gate, "check_journal", missing)
    with pytest.raises(ValueError, match="Missing reviewed"):
        gate.values(record)


def test_release_trace_rejects_missing_turn_and_unaccounted_tokens():
    from site_peak import check_turns

    step = {
        "completion_tokens": 1,
        "history_sha256": "a" * 64,
        "response_sha256": "b" * 64,
    }
    case = {
        "passed": True,
        "output_tokens": 2,
        "turns": [
            dict(step, phase="tool_selection"),
            dict(step, phase="final_answer"),
        ],
    }
    check_turns(case)
    case["output_tokens"] = 1
    with pytest.raises(ValueError, match="ticket total"):
        check_turns(case)
    case["turns"].pop()
    with pytest.raises(ValueError, match="per-turn evidence"):
        check_turns(case)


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


def test_peak_cannot_be_switched_to_the_four_client_shipping_binding(
    monkeypatch, tmp_path
):
    template = (gate.SITE / "index.html.in").read_text()
    (tmp_path / "index.html.in").write_text(
        template.replace(
            "<strong>{{ peak_rate }}</strong>",
            "<strong>{{ rate }}</strong>",
            1,
        )
    )
    monkeypatch.setattr(gate, "SITE", tmp_path)
    with pytest.raises(ValueError, match="headline"):
        gate.render(gate.values(gate.current_record()))


@pytest.mark.parametrize(
    "old,wrong",
    [
        ("<h3>{{ peak_rate }}</h3>", "<h3>{{ rate }}</h3>"),
        ('value="{{ comparison_rate }}"', 'value="{{ peak_rate }}"'),
        ("{{ release_single_decode }} tok/s", "{{ peak_decode }} tok/s"),
        (
            '<strong>{{ comparison_rate }}</strong\n                  ><span class="mobile-unit"',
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


def test_four_client_chart_uses_matched_evidence_and_preserves_the_latest_control():
    from site_comparison import comparison_values, measured_profiles

    docs = ROOT / "docs/evidence"
    catalog = gate.load(ROOT / "website/four-client-profiles.json")
    record = gate.current_record()
    reference = gate.load(docs / "qualified-agents.json")
    profiles = measured_profiles(
        docs,
        catalog,
        gate.load(docs / "macos-agent-peers.json"),
        record["hardware"],
        reference,
    )
    newest, measured, control = max(profiles, key=lambda p: p[0]["recorded_at"])
    faster = dict(
        measured, correct_per_minute=2 * measured["correct_per_minute"]
    )
    failing = dict(faster, passed=faster["requested"] - 1)
    assert (
        comparison_values(
            profiles, [(failing, "2027-01-02", "Probe", "/probe")]
        )["comparison_source"]
        != "/probe"
    )
    promoted = comparison_values(
        profiles, [(faster, "2027-01-02", "Installer", "/installer")]
    )
    assert promoted["comparison_source"] == "/installer"
    assert (
        promoted["nano77cache_rate"] == f"{control['correct_per_minute']:.2f}"
    )
    assert promoted["nano77cache_source"] == newest["source"]
    with pytest.raises(ValueError, match="Register"):
        measured_profiles(docs, [], {}, {}, reference)
    wrong = [dict(entry, sha256="0" * 64) for entry in catalog]
    with pytest.raises(ValueError, match="published source"):
        measured_profiles(
            docs,
            wrong,
            gate.load(docs / "macos-agent-peers.json"),
            record["hardware"],
            reference,
        )


def test_runtime_quality_rejects_substitution_of_another_worker(tmp_path):
    catalog = gate.load(ROOT / "website/four-client-profiles.json")
    latest = max(catalog, key=lambda row: row["recorded_at"])
    docs = ROOT / "docs/evidence"
    pointer = latest["quality"]
    (tmp_path / latest["file"]).write_bytes(
        (docs / latest["file"]).read_bytes()
    )
    report = gate.load(docs / pointer["file"])
    report["native_sha256"] = "0" * 64
    raw = json.dumps(report).encode()
    (tmp_path / pointer["file"]).write_bytes(raw)
    pointer["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="paired benchmark build"):
        gate.latest_quality(tmp_path, catalog)


def test_peak_is_the_best_fully_correct_pair_and_never_an_individual_seed():
    import site_peak

    measured = gate.current_record()
    d = gate.values(measured)
    historic = gate.load(ROOT / "docs/evidence/qwen4-m2max.json")
    candidates = []
    for mode in ("default", "buffered", "embedded"):
        rows = [
            r["single"] for r in historic["initial_trials"] if r["mode"] == mode
        ]
        if all(all(c["passed"] for c in r["cases"]) for r in rows):
            candidates.append(1920 / sum(r["wall_s"] for r in rows))
    for path in (gate.PUBLIC / "benchmarks/recurrent").glob("v*.json"):
        rows = gate.load(path)["trials"]
        if all(all(c["passed"] for c in r["cases"]) for r in rows):
            candidates.append(1920 / sum(r["elapsed_s"] for r in rows))
    assert d["peak_rate"] == f"{max(candidates):.2f}"
    original = gate.load(
        gate.PUBLIC / "benchmarks/recurrent" / (measured["tag"] + ".json")
    )["trials"]
    assert d["release_single_passed"] == sum(
        c["passed"] for t in original for c in t["cases"]
    )
    tokens = sum(c["output_tokens"] for t in original for c in t["cases"])
    assert d["release_single_tokens"] == f"{tokens:,}"
    assert d["release_single_decode"] == (
        f"{tokens / sum(t['decode_s'] for t in original):.2f}"
    )
    damaged = copy.deepcopy(original)
    damaged[0]["cases"].pop()
    with pytest.raises(ValueError):
        site_peak.cohort(
            damaged,
            "test",
            "today",
            "local",
            original[0]["runbook_sha256"],
            True,
        )
    damaged = copy.deepcopy(original)
    damaged[0]["cases"][0]["checks"]["receipt"] = not damaged[0]["cases"][0][
        "checks"
    ]["receipt"]
    with pytest.raises(ValueError):
        site_peak.cohort(
            damaged,
            "test",
            "today",
            "local",
            original[0]["runbook_sha256"],
            True,
        )
