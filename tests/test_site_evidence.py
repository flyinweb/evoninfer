"""Publishing fails closed when a release, raw case, source or public claim changes."""

import copy
import hashlib
import json
import subprocess
import sys
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import site_evidence as gate  # noqa: E402


@pytest.mark.parametrize("changed_client", [False, True])
def test_tag_checks_pair_the_original_client_with_verified_publication_files(
    tmp_path, monkeypatch, changed_client
):
    import ci_release_evidence as ci
    import release_surfaces

    repo = tmp_path / "checkout"
    repo.mkdir()
    monkeypatch.setattr(ci, "ROOT", repo)
    monkeypatch.setattr(release_surfaces, "ROOT", repo)

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True
        ).strip()

    def commit():
        git("add", ".")
        git(
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.org",
            "commit",
            "--no-gpg-sign",
            "-qm",
            "fixture",
        )
        return git("rev-parse", "HEAD")

    git("init", "-q")
    git("remote", "add", "origin", str(repo))
    checker = repo / "scripts/site_evidence.py"
    worker = repo / "src/evoninfer/worker.py"
    record = repo / "website/public/releases/v1.0.0.json"
    for path in (checker, worker, record):
        path.parent.mkdir(parents=True)
    checker.write_text(
        "from pathlib import Path\n"
        "assert Path('README.md').read_text() == 'published'\n"
        "Path('checked').touch()\n"
    )
    worker.write_text("original")
    readme = repo / "README.md"
    readme.write_text("original")
    (repo / "CHANGELOG.md").write_text("original")
    source = commit()
    checker.write_text("raise AssertionError('Do not execute later code')\n")
    if changed_client:
        worker.write_text("different")
    readme.write_text("published")
    tag = "v1.0.0"
    digest = "a" * 64
    record.write_text(json.dumps(dict(source=source, tag=tag, sha256=digest)))
    revision = commit()
    receipt = tmp_path / "receipt.json"
    proof = dict(
        tag=tag,
        website_commit=revision,
        installer_sha256=digest,
        qualification_sha256=hashlib.sha256(record.read_bytes()).hexdigest(),
    )
    git("checkout", "--detach", "-q", source)
    receipt.write_text(json.dumps(proof))
    if changed_client:
        with pytest.raises(ValueError, match="worker.py"):
            ci.restore(tag, receipt)
        assert readme.read_text() == "original"
        return

    for field in ("tag", "installer_sha256", "qualification_sha256"):
        receipt.write_text(json.dumps({**proof, field: "b" * 64}))
        with pytest.raises(ValueError, match="Invalid release|does not match"):
            ci.restore(tag, receipt)
        assert readme.read_text() == "original"
        assert not record.exists()

    receipt.write_text(json.dumps(proof))
    readme.write_text("local edit")
    with pytest.raises(ValueError, match="modified publication files"):
        ci.restore(tag, receipt)
    assert readme.read_text() == "local edit"
    git("restore", "README.md")
    ci.restore(tag, receipt)
    assert git("rev-parse", "HEAD") == source
    assert (repo / "checked").exists()
    assert git("diff", "--cached", "--name-only").splitlines() == [
        "README.md",
        "website/public/releases/v1.0.0.json",
    ]


def test_browser_qualification_counts_form_submissions_and_allows_repeated_reads():
    from urllib.error import HTTPError
    from urllib.request import ProxyHandler, build_opener

    from check_work_automation import local_form

    client = build_opener(ProxyHandler({}))
    with local_form() as (origin, receipt, submissions):
        with pytest.raises(HTTPError, match="404"):
            client.open(origin + "/receipt")
        with pytest.raises(HTTPError, match="400"):
            client.open(origin + "/verify", data=b"code=RED")
        assert submissions == []
        with client.open(origin + "/verify", data=b"code=GREEN") as first:
            assert receipt in first.read().decode()
        for _ in range(2):
            with client.open(origin + "/receipt") as read:
                assert receipt in read.read().decode()
        assert len(submissions) == 1
        with client.open(origin + "/verify", data=b"code=GREEN") as second:
            assert second.status == 200
        assert len(submissions) == 2


def test_promotion_waits_for_the_public_release_list_without_accepting_stale_data():
    from publish_mac_site import wait_for_public_listing

    old = [{"tag_name": "v0.1.0-preview.3"}]
    current = [{"tag_name": "v0.2.0"}, *old]
    sequence = iter([old, old, current])
    waits = []
    wait_for_public_listing(
        "v0.2.0", lookup=lambda: next(sequence), sleep=waits.append
    )
    assert waits == [2, 4]
    with pytest.raises(TimeoutError, match="has not reported"):
        wait_for_public_listing(
            "v0.2.0", lookup=lambda: old, sleep=lambda _: None
        )
    with pytest.raises(ValueError, match="newer public"):
        wait_for_public_listing("v0.1.0-preview.3", lookup=lambda: current)


def test_vercel_upload_includes_signed_release_inputs(tmp_path):
    import subprocess

    # Vercel applies the website ignore file to the full checkout in production.
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / ".gitignore").write_bytes(
        (ROOT / "website/.vercelignore").read_bytes()
    )
    tag = gate.current_release()["tag"]
    required = [
        "README.md",
        "scripts/site_evidence.py",
        "scripts/release_surfaces.py",
        "scripts/console_layout.py",
        f"website/public/assets/releases/{tag}/capture.json",
    ]
    result = subprocess.run(
        ["git", "-C", tmp_path, "check-ignore", "--no-index", "--", *required],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stdout or result.stderr


def test_work_access_evidence_rejects_leaked_visits_and_unrelated_errors():
    from release_surfaces import check_browser_boundaries, check_work_boundaries

    browser = {
        "preset": "Workspace essentials",
        "visit_tool": "browser_open",
        "requests_before_approval": 0,
        "origin_approved": True,
        "form_submissions": 1,
        "receipt_verified": True,
        "saved_site_reference_verified": True,
        "approval_after_removal": "rejected",
        "requests_after_removal": 0,
    }
    denial = dict(
        app="Calculator", method="getApp", reason="SESSION_LOCKED", tool_calls=1
    )
    helper = {"denial": denial, "work_method": "getCapabilities"}
    check_browser_boundaries(
        dict(browser, preset="Standard mode"), "Standard mode"
    )
    with pytest.raises(ValueError, match="Standard mode"):
        check_browser_boundaries(browser, "Standard mode")
    check_work_boundaries(browser, helper)
    check_work_boundaries(
        browser, dict(helper, denial=dict(denial, reason="APP_ACCESS_DENIED"))
    )
    for change in (
        dict(visit_tool="web_fetch"),
        dict(requests_before_approval=1),
        dict(form_submissions=2),
        dict(form_submissions=True),
        dict(receipt_verified=False),
        dict(saved_site_reference_verified=False),
        dict(requests_after_removal=1),
        dict(approval_after_removal="allowed"),
    ):
        with pytest.raises(ValueError, match="revocation"):
            check_work_boundaries(browser | change, helper)
    for change in (
        dict(reason="TIMEOUT"),
        dict(method="getCapabilities"),
        dict(tool_calls=2),
    ):
        with pytest.raises(ValueError, match="refusal"):
            check_work_boundaries(browser, dict(helper, denial=denial | change))
    with pytest.raises(ValueError, match="refusal"):
        check_work_boundaries(browser, {"denial": denial})


def test_signed_edits_require_shipped_source_and_both_routes():
    import release_surfaces

    tag = "v0.5.0"
    release = gate.load(gate.PUBLIC / "releases" / (tag + ".json"))
    report = gate.load(
        gate.PUBLIC / "assets/releases" / tag / "edit-routing.json"
    )
    release_surfaces.check_edit_routing(release, report)
    with pytest.raises(ValueError, match="same signed installer"):
        release_surfaces.check_edit_routing(
            release, dict(report, source="f" * 40)
        )
    for index, change in (
        (0, dict(speculative_accepted=0)),
        (
            0,
            dict(recent_sources="?" + report["cases"][0]["recent_sources"][1:]),
        ),
        (1, dict(exact_answer=False)),
        (2, dict(speculative_accepted=1)),
        (2, dict(recent_sources="")),
        (0, dict(expert_rows=0)),
    ):
        broken = copy.deepcopy(report)
        broken["cases"][index].update(change)
        with pytest.raises(ValueError, match="routing or trace"):
            release_surfaces.check_edit_routing(release, broken)


def test_signed_edit_rejects_wrong_text_partial_stream_and_bad_trace():
    from check_signed_edits import check_case

    connection = MagicMock()
    response = connection.open.return_value.__enter__.return_value
    response.headers = {"X-Request-ID": "req_check"}
    events = [
        b'data: {"choices":[{"delta":{"content":"0.07"}}]}',
        b'data: {"usage":{"completion_tokens":2}}',
        b"data: [DONE]",
    ]
    response.__iter__.return_value = events
    row = dict(
        status=200,
        native={},
        output_tokens=2,
        token_path="TT",
        expert_path=[list(range(8)), None],
    )
    connection.request.return_value = row
    case = check_case(connection, "read-rate", {}, "0.07")
    assert case["expert_rows"] == 1 and case["speculative_accepted"] == 0
    connection.request.assert_called_once_with("/evoninfer/traces/req_check")
    with pytest.raises(ValueError, match="incorrect streamed"):
        check_case(connection, "read-rate", {}, "0.09")
    response.__iter__.return_value = events[:-1]
    with pytest.raises(ValueError, match="incomplete"):
        check_case(connection, "read-rate", {}, "0.07")
    response.__iter__.return_value = events
    with pytest.raises(ValueError, match="unexpected route"):
        check_case(connection, "read-edit", {}, "0.07")
    del row["expert_path"]
    assert check_case(connection, "read-rate", {}, "0.07")["expert_rows"] == 0
    row["token_path"] = "TD"
    with pytest.raises(ValueError, match="unexpected route"):
        check_case(connection, "read-rate", {}, "0.07")


def test_signed_setup_capture_rejects_an_internal_overlap():
    import release_surfaces
    from console_layout import (
        REPORTED_SETUP_WIDTH,
        check_settings,
        check_setup,
        check_unchecked_setup,
    )

    assert not release_surfaces.layout_roles("v0.2.0")
    assert release_surfaces.layout_roles("v0.2.1") == ("setup", "settings")
    box = dict(
        checkboxWidth=16,
        textWidth=170,
        textGap=8,
        textEnd=735,
        fieldEnd=766,
        formEnd=766,
        hitHeight=32,
        panelGap=18,
        viewport=1280,
        pageWidth=1280,
        touch=False,
        downloadSelectHeight=21,
        weightSelectHeight=21,
        textCenterInset=8,
        textFieldInsetY=5,
    )
    check_setup(box)
    for change in (
        dict(checkboxWidth=318),
        dict(textEnd=834),
        dict(panelGap=-12),
    ):
        with pytest.raises(ValueError, match="bounds"):
            check_setup(box | change)
    for height in (0, 53):
        with pytest.raises(ValueError, match="select heights"):
            check_setup(box | {"downloadSelectHeight": height})
    old_capture = box.copy()
    del old_capture["downloadSelectHeight"]
    del old_capture["weightSelectHeight"]
    del old_capture["textCenterInset"]
    del old_capture["textFieldInsetY"]
    check_setup(old_capture, legacy_capture=True)
    with pytest.raises(ValueError, match="select heights"):
        check_setup(old_capture)
    unchecked = dict(
        box,
        viewport=REPORTED_SETUP_WIDTH,
        pageWidth=REPORTED_SETUP_WIDTH,
        draftChecked=False,
        draftEnabled=True,
        textLines=1,
    )
    check_unchecked_setup(unchecked)
    for key in ("textCenterInset", "textFieldInsetY"):
        with pytest.raises(ValueError, match="same row"):
            check_setup(box | {key: -17})
    for mismatch in (
        dict(textLines=3),
        dict(draftChecked=True),
        dict(draftEnabled=False),
    ):
        with pytest.raises(ValueError, match="single-line"):
            check_unchecked_setup(unchecked | mismatch)
    with pytest.raises(ValueError, match="transparent"):
        check_settings(
            dict(transparentOuter=False, groupRadius=14, groupRows=4)
        )


def test_shipping_gallery_rejects_wrong_dmg_and_stale_readme(tmp_path):
    import shutil

    import release_surfaces

    public = ROOT / "website/public"
    record = gate.current_release()
    tag = record["tag"]
    gallery = Path("assets/releases") / tag
    copied = tmp_path / "website/public" / gallery
    shutil.copytree(public / gallery, copied)
    if tag == "v0.9.0":
        catalog = Path("src/evoninfer/data/weights-catalog.json")
        (tmp_path / catalog).parent.mkdir(parents=True)
        shutil.copyfile(ROOT / catalog, tmp_path / catalog)
    (tmp_path / "README.md").write_bytes((ROOT / "README.md").read_bytes())
    home = (public / "index.html").read_text()
    article = (public / f"blog/releases/{tag}/index.html").read_text()
    release_surfaces.local(tmp_path, record, home, article)
    if tag == "v0.9.0":
        path = copied / "weights.json"
        original = path.read_bytes()
        for field, value in (
            ("image_sha256", "0" * 64),
            ("simulated_ram_bytes", 96 << 30),
            ("revision", "0" * 40),
        ):
            path.write_text(json.dumps(json.loads(original) | {field: value}))
            with pytest.raises(ValueError, match="signed"):
                release_surfaces.local(tmp_path, record, home, article)
        for stage, field, value in (
            ("mock", "peak_resident_bytes", (12 << 30) + 1),
            ("native_restart", "context", 16384),
            ("rollback", "weights", "iq1-research-v1"),
            ("rollback", "tool_requests", 1),
        ):
            broken = json.loads(original)
            broken[stage][field] = value
            path.write_text(json.dumps(broken))
            with pytest.raises(ValueError, match="Failed signed IQ1"):
                release_surfaces.local(tmp_path, record, home, article)
        path.write_bytes(original)
    if tag == "v0.5.0":
        for phrase in (
            "seconds to answer a greeting",
            "seconds to read a file",
            "Peak resident memory reached",
        ):
            with pytest.raises(ValueError, match="Stale disk-backed Work"):
                release_surfaces.local(
                    tmp_path,
                    record,
                    home,
                    article.replace(phrase, "unverified"),
                )
    with pytest.raises(ValueError, match="different signed installer"):
        release_surfaces.local(
            tmp_path, {**record, "sha256": "0" * 64}, home, article
        )
    with pytest.raises(ValueError, match="mobile"):
        release_surfaces.local(
            tmp_path,
            record,
            home.replace("usage-mobile.png", "old.webp"),
            article,
        )
    (tmp_path / "README.md").write_text("# EvonWork\n")
    with pytest.raises(ValueError, match="GitHub README"):
        release_surfaces.local(tmp_path, record, home, article)


def test_github_rejects_stale_default_branch_image_and_missing_release_image():
    import base64
    import hashlib

    import release_surfaces

    record = gate.current_release()
    tag = record["tag"]
    base = "/assets/releases/" + tag
    body = "\n".join(
        f"![{r}]({release_surfaces.ORIGIN}{base}/{r}.png)"
        for r in release_surfaces.featured_roles(tag)
    )
    release = dict(tag_name=tag, draft=False, prerelease=False, body=body)
    repo = {"default_branch": "trunk"}

    def content(path, ref):
        assert ref == "trunk"
        raw = (ROOT / path).read_bytes()
        return {
            "content": base64.b64encode(raw).decode(),
            "sha": hashlib.sha1(
                f"blob {len(raw)}\0".encode() + raw
            ).hexdigest(),
        }

    release_surfaces.github(record, repo, release, content)
    for role in ("browser", "computer-use"):
        with pytest.raises(ValueError, match=f"lacks its {role} screenshot"):
            release_surfaces.github(
                record,
                repo,
                {**release, "body": body.replace(f"![{role}]", f"[{role}]")},
                content,
            )
    with pytest.raises(ValueError, match="different server screenshot"):
        release_surfaces.github(
            record,
            repo,
            release,
            lambda p, b: (
                {"sha": "wrong"} if p.endswith("/server.png") else content(p, b)
            ),
        )
    with pytest.raises(ValueError, match="lacks its usage screenshot"):
        release_surfaces.github(
            record,
            repo,
            {**release, "body": body.replace("![usage]", "[usage]")},
            content,
        )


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


@pytest.mark.parametrize(
    ("gib", "guest", "physical", "identifier"),
    [
        (96, False, True, "Mac14,5"),
        (16, True, True, "VirtualMac2,1"),
        (16, False, True, "VirtualMac2,1"),
    ],
)
def test_memory_evidence_rejects_a_mislabeled_16gb_host(
    tmp_path, gib, guest, physical, identifier
):
    import release_qualification as daily

    report = dict(
        host={"ram_bytes": gib << 30},
        virtual_mac=guest,
        physical_16gb=physical,
        model_identifier=identifier,
    )
    with pytest.raises(ValueError, match="physical 16 GB Mac"):
        daily.check_daily(tmp_path, dict(tag="v0.5.0", paged_model=report))


def test_whole_system_record_binds_the_machine_installer_and_work(tmp_path):
    import release_qualification as daily

    tag = "v0.5.0"
    gallery = json.loads(
        (gate.PUBLIC / "assets/releases" / tag / "capture.json").read_bytes()
    )
    release = dict(
        tag=tag,
        source=gallery["source"],
        sha256=gallery["dmg_sha256"],
        paged_model={
            "model_revision": "a" * 40,
            "files": [{"digest": "b" * 64, "size": 20 << 30}],
        },
    )
    qualification = dict(
        **release["paged_model"],
        reader="test reader",
        variant="GGUF UD-IQ1_S",
        budget_bytes=12 << 30,
        memory=dict(
            limit_bytes=12 << 30, peak_resident_bytes=10 << 30, blocked=False
        ),
        result=dict(
            text="42",
            tool_requests=2,
            agent="Verified tool, status and receipt",
            profile={"kernel": "test reader"},
        ),
        passed=True,
        context=16384,
        slots=1,
        model_identifier="VirtualMac2,1",
        virtual_mac=True,
        physical_16gb=False,
        work=gallery["checks"]["paged_work"],
    )
    host = qualification["host"] = {"ram_bytes": 16 << 30}
    report = dict(
        tag=tag,
        source=release["source"],
        image_sha256=release["sha256"],
        qualification=qualification,
        wizard=dict(
            host=host,
            passed=True,
            stage="Engine ready",
            used_recommended_profile=True,
            result=qualification["result"],
        ),
        setup=dict(
            host=host,
            variant=qualification["variant"],
            recommended=qualification["variant"],
            engine_limit_bytes=12 << 30,
            available_to_system=4 << 30,
            disk_weight_bytes=20 << 30,
            slots=1,
            context=16384,
            paged_reader=True,
            blocks=[],
        ),
    )
    entry = release["whole_machine_16gb"] = {"system": "macOS guest"}
    path = tmp_path / daily.receipt_files(release)["small_mac_sha256"]
    path.parent.mkdir(parents=True)

    def write_record():
        path.write_text(json.dumps(report))
        entry["report_sha256"] = daily.sha256(path)

    write_record()
    daily.check_whole_machine(tmp_path, release)
    entry["ready_image_sha256"] = "0" * 64
    ready = tmp_path / daily.receipt_files(release)["small_mac_ready_sha256"]
    ready.write_bytes(b"changed capture")
    with pytest.raises(ValueError, match="setup-16gb-ready.png"):
        daily.check_whole_machine(tmp_path, release)
    entry["ready_image_sha256"] = daily.sha256(ready)
    daily.check_whole_machine(tmp_path, release)
    entry["system"] = "physical Mac"
    with pytest.raises(ValueError, match="virtualization label"):
        daily.check_whole_machine(tmp_path, release)
    entry["system"] = "macOS guest"
    host["ram_bytes"] = 96 << 30
    write_record()
    with pytest.raises(ValueError, match="hardware"):
        daily.check_whole_machine(tmp_path, release)
    host["ram_bytes"] = 16 << 30
    qualification["work"]["calls"][0]["status"] = 499
    write_record()
    with pytest.raises(ValueError, match="Work session"):
        daily.check_whole_machine(tmp_path, release)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="report changed"):
        daily.check_whole_machine(tmp_path, release)


def test_signed_edit_counts_are_not_a_speed_measurement():
    record = gate.current_release()
    edits = gate.edit_verification(record)
    assert edits["edit_tag"] == record["tag"]
    assert (
        edits["edit_cases"]
        == f"/assets/releases/{record['tag']}/edit-routing.json"
    )
    assert 0 < edits["edit_accepted"] <= edits["edit_tokens"]
    with pytest.raises(ValueError, match="same signed installer"):
        gate.edit_verification(dict(record, sha256="0" * 64))


def test_daily_download_and_dated_measurements_stay_distinct(
    tmp_path, monkeypatch
):
    import shutil
    from datetime import datetime, timedelta, timezone

    import release_qualification as daily

    measured = gate.current_record()
    ref = daily.reference(gate.PUBLIC, measured, "a" * 64)
    now = datetime.now(timezone.utc)
    release = {
        "schema": 1,
        "protocol": daily.PROTOCOL,
        "tag": "v99.0.0",
        "source": "b" * 40,
        "image": "EvonWork-99.0.0-arm64.dmg",
        "bytes": 12345,
        "sha256": "c" * 64,
        "worker_sha256": "d" * 64,
        "kernel_source_sha256": ref["kernel_source_sha256"],
        "started_at": (now - timedelta(seconds=1)).isoformat(),
        "completed_at": now.isoformat(),
        "checks": {
            "offline_workspace": True,
            "model_listed": True,
            "streamed_answer": "42",
            "tool_requests": 2,
            "tool_receipt_verified": True,
        },
        "performance_reference": ref,
        "background_service": {
            "launcher_exit_answer": "42",
            "recovered_answer": "42",
            "managed_pid_changed": True,
            "manual_stop_survived_throttle": True,
            "agent_profile": "throughput",
            "runtime_before": "1" * 32,
            "runtime_after": "2" * 32,
        },
    }
    release["paged_model"] = gate.load(gate.PUBLIC / "releases/v0.7.0.json")[
        "paged_model"
    ]
    # A future daily build needs its own signed routing receipt as well.
    original_load = gate.load
    example = original_load(
        gate.PUBLIC / "assets/releases/v0.5.0/edit-routing.json"
    )

    def load_fixture(path):
        if path == gate.PUBLIC / "assets/releases/v99.0.0/edit-routing.json":
            return dict(
                example,
                tag=release["tag"],
                source=release["source"],
                image_sha256=release["sha256"],
            )
        return original_load(path)

    monkeypatch.setattr(gate, "load", load_fixture)
    data = gate.values(measured, release)
    assert data["edit_tag"] == release["tag"]
    assert (
        data["tag"] == release["tag"]
        and data["measured_tag"] == measured["tag"]
    )
    assert data["evidence"] == f"/benchmarks/{measured['tag']}.json"
    assert (
        data["release_single_source"]
        == f"/benchmarks/recurrent/{measured['tag']}.json"
    )
    assert data["qualification_url"] == "/releases/v99.0.0.json"
    assert "sources match" in data["qualification_label"]
    page = gate.render(data)
    assert f"/download/v99.0.0/{release['image']}" in page
    assert f"Signed installer diagnostics · {data['measured_title']}" in page
    assert "Signed installer diagnostics · 99.0.0" not in page
    changed = dict(release, kernel_source_sha256="e" * 64)
    assert (
        "sources differ"
        in gate.values(measured, changed)["qualification_label"]
    )

    shutil.copytree(gate.PUBLIC / "benchmarks", tmp_path / "benchmarks")
    (tmp_path / "releases").mkdir()
    (tmp_path / "releases/v99.0.0.json").write_text(json.dumps(release))
    monkeypatch.setattr(gate, "PUBLIC", tmp_path)
    assert gate.current_release() == release
    assert gate.current_record() == measured
    assert "qualification_sha256" in daily.receipt_files(release)
    assert "qualification_sha256" not in daily.receipt_files(measured)
    background = release["background_service"]
    for override in (
        {"recovered_answer": ""},
        {"runtime_after": background["runtime_before"]},
        {"manual_stop_survived_throttle": False},
    ):
        with pytest.raises(ValueError, match="crash recovery qualification"):
            daily.check_daily(
                tmp_path,
                dict(release, background_service=background | override),
            )
    for field in release["checks"]:
        bad = dict(release, checks={**release["checks"], field: False})
        with pytest.raises(ValueError, match="Missing successful"):
            daily.check_daily(tmp_path, bad)
    with pytest.raises(ValueError, match="measured installer ledgers"):
        daily.check_daily(
            tmp_path,
            dict(
                release,
                performance_reference=dict(ref, case_ledger_sha256="0" * 64),
            ),
        )
    with pytest.raises(ValueError, match="identity or measurement"):
        daily.check_daily(
            tmp_path,
            dict(release, performance_reference=dict(ref, tag=release["tag"])),
        )
    monkeypatch.setattr(daily, "kernel_id", lambda *_: "e" * 64)
    with pytest.raises(ValueError, match="Kernel identity differs"):
        daily.check_daily(tmp_path, release, root=tmp_path)


def test_kernel_identity_tracks_build_inputs_independently_of_client_changes():
    import release_qualification as daily

    entries = [
        (path + "/file", "100644 blob " + "a" * 40)
        for path in daily.KERNEL_INPUTS
    ]
    original = daily.kernel_hash(entries)
    overlay = ("native/evon-ple/evon_ple.cpp", "100644 blob " + "c" * 40)
    builder = ("scripts/build_paged_reader.py", "100644 blob " + "e" * 40)
    with pytest.raises(ValueError, match="build_paged_reader"):
        daily.kernel_hash([*entries, overlay])
    with pytest.raises(ValueError, match="evon-ple"):
        daily.kernel_hash([*entries, builder])
    assert daily.kernel_hash([*entries, overlay, builder]) != original
    assert (
        daily.kernel_hash(
            [
                ("src/evoninfer/static/style.css", "100644 blob " + "b" * 40),
                *reversed(entries),
            ]
        )
        == original
    )
    assert (
        daily.kernel_hash(
            [
                *entries,
                (
                    "native/nanoattention/src/new.metal",
                    "100644 blob " + "c" * 40,
                ),
            ]
        )
        != original
    )
    assert (
        daily.kernel_hash(
            [(entries[0][0], "100644 blob " + "d" * 40), *entries[1:]]
        )
        != original
    )
    with pytest.raises(ValueError, match="Missing native kernel inputs"):
        daily.kernel_hash(entries[1:])


def test_signed_selfcheck_requires_real_tool_and_export_evidence():
    import release_surfaces

    assert "selfcheck" in release_surfaces.featured_roles("v0.6.0")
    assert "selfcheck" not in release_surfaces.layout_roles("v0.5.0")
    report = {
        "schema": "evoninfer.selfcheck.v1",
        "mode": "verify",
        "status": "partial",
        "tool_requests": 2,
        "checks": {
            "Agent tools": "pass",
            "Streaming answer": "pass",
            "Model integrity": "skipped",
        },
        "export_matches_history": True,
    }
    release_surfaces.check_selfcheck(report)
    for field, value in (
        ("status", "pass"),
        ("tool_requests", 1),
        ("mode", "preflight"),
        ("export_matches_history", False),
        ("checks", report["checks"] | {"Agent tools": "fail"}),
        ("checks", report["checks"] | {"Model integrity": "pass"}),
    ):
        with pytest.raises(ValueError, match="signed self-check"):
            release_surfaces.check_selfcheck(report | {field: value})


@pytest.mark.browser
def test_release_export_waits_for_the_manual_report(tmp_path):
    """A passing startup report can be visible while the live check runs."""
    from capture_mac_release import check_selfcheck_export
    from playwright.sync_api import sync_playwright

    startup = {"id": "old", "mode": "startup", "runtime_id": "local"}
    live = {
        "id": "fresh",
        "mode": "verify",
        "schema": "evoninfer.selfcheck.v1",
        "status": "partial",
        "checks": [],
        "measurements": {"tool_requests": 2},
    }
    store = MagicMock()
    store.setting.side_effect = [[startup], [live, startup]]
    connection = MagicMock()
    connection.credentials.return_value = ("localhost", "private-key")
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page()
        page.set_content("""
            <nav id="sidebar"><button data-page="reports">Reports</button></nav>
            <button id="run">Run live check</button>
            <article class="report-main">
              <div class="report-label">Engine startup · Today</div>
              Live tests passed. Verified on the current engine instance.
              <button id="save">Export JSON</button>
            </article>
        """)
        page.evaluate(
            """([startup, live]) => {
                let report = startup;
                document.querySelector('#run').onclick = () => setTimeout(() => {
                    report = live;
                    document.querySelector('.report-label').textContent = 'Live check · Today';
                }, 350);
                document.querySelector('#save').onclick = () => {
                    const a = document.createElement('a');
                    a.href = URL.createObjectURL(new Blob([JSON.stringify(report)]));
                    a.download = 'report.json';
                    a.click();
                };
            }""",
            [startup, live],
        )
        result = check_selfcheck_export(page, tmp_path, store, connection)
        browser.close()
    assert result["mode"] == "verify"
    assert result["export_matches_history"]


@pytest.mark.parametrize("phase", ["generating", "queued"])
def test_capture_requires_quiet_engine_before_restart(monkeypatch, phase):
    import capture_mac_release as capture

    clock = MagicMock()
    clock.monotonic.side_effect = lambda: clock.sleep.call_count * 0.5
    monkeypatch.setattr(capture, "time", clock)
    connection = MagicMock()
    idle = {"generating": 0, "queued": 0}
    busy = {**idle, phase: 1}
    connection.request.side_effect = [idle, idle, busy, *([idle] * 5)]
    capture.wait_for_idle(connection)
    assert connection.request.call_count == 8
    connection.request.side_effect = None
    connection.request.return_value = busy
    with pytest.raises(ValueError, match="did not drain"):
        capture.wait_for_idle(connection, timeout=3)
