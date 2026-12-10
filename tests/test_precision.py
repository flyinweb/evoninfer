"""Check the offline, same-model hardware planner and its public CLI."""

import json

import pytest

from evoninfer import cli, config, precision


def test_32_gib_text_q3_and_release_budget(monkeypatch, capsys):
    def forbidden():
        pytest.fail("Simulated hardware must not query the local device")

    monkeypatch.setattr(precision.hardware, "identity", forbidden)
    assert cli.main(["models", "precisions", "--ram-gib", "32", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["model"] == config.MODEL
    assert report["budget_bytes"] == 24 * precision.GIB
    by_name = {v["name"]: v for v in report["variants"]}
    assert (
        by_name["MLX Q3 text"]["resident_headroom_bytes"]
        == 24 * precision.GIB - 24324861839
    )
    release = by_name["MLX Q4"]
    assert (release["repository"], release["revision"]) == config.MODEL_FILES[
        "target"
    ]
    assert release["resident_headroom_bytes"] < 0
    assert [v for v in report["variants"] if v["status"] == "release"] == [
        release
    ]
    assert (
        report["release_with_draft_bytes"]
        == release["weight_bytes"] + 790326352
    )
    assert (
        by_name["GGUF Q2_K"]["weight_bytes"]
        > by_name["MLX Q3 text"]["weight_bytes"]
    )


def test_detected_ram_and_explicit_cap(monkeypatch):
    monkeypatch.setattr(
        precision.hardware,
        "identity",
        lambda: {"ram_bytes": 48 * precision.GIB},
    )
    report = precision.plan(total_mib=24576)
    assert report["budget_bytes"] == 24 * precision.GIB
    assert "48 GiB RAM" in precision.display(report)
    oversized = precision.plan(16, total_mib=102400)
    assert all(v["resident_headroom_bytes"] < 0 for v in oversized["variants"])
    monkeypatch.setattr(
        precision.hardware, "identity", lambda: {"ram_bytes": None}
    )
    with pytest.raises(ValueError, match="--ram-gib"):
        precision.plan()


@pytest.mark.parametrize(
    "arguments", [["--ram-gib", "0"], ["--total-mib", "-1"]]
)
def test_invalid_plan_exits_before_loading_weights(arguments):
    assert cli.main(["models", "precisions", *arguments]) == 2


def test_fetch_still_uses_the_release_path(monkeypatch):
    downloads = []
    monkeypatch.setattr(
        cli, "_fetch", lambda workers: downloads.append((config.MODEL, workers))
    )
    assert cli.main(["models", "fetch"]) == 0
    assert cli.main(["models", "fetch", "--workers", "8"]) == 0
    assert downloads == [(config.MODEL, 4), (config.MODEL, 8)]
