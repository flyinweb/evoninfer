"""AX-05/08/09. Check reader identity without interrupting a real process."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import adaptive_reader_exit

    return adaptive_reader_exit


@pytest.mark.parametrize(
    "change",
    [
        "live_image",
        "prefix",
        "binary",
        "shard",
        "socket",
        "dead",
        "finished",
        "empty",
    ],
)
def test_refuse_unowned_child_or_incomplete_trigger(
    driver, tmp_path, monkeypatch, change
):
    binary, shard, other = (
        tmp_path / n for n in ("llama-server", "shard", "other")
    )
    for item in (binary, shard, other):
        item.touch()
    monkeypatch.setattr(driver.adaptive, "DESTINATION", tmp_path)
    monkeypatch.setattr(driver.guarded, "FOLDER", tmp_path)
    monkeypatch.setattr(driver.guarded, "EXPERT", shard)
    monkeypatch.setattr(
        driver,
        "executable",
        lambda pid: other if change == "live_image" else binary,
    )
    args = [*driver.PREFIX, binary, "--model", shard, "--host", "local"]
    if change in ("prefix", "binary", "shard", "socket"):
        args[{"prefix": 2, "binary": 3, "shard": 5, "socket": 7}[change]] = (
            other
        )
    child = Mock(args=args, pid=1)
    child.poll.return_value = 0 if change == "dead" else None
    reader = SimpleNamespace(process=child, socket="local")
    frames = [b'data: {"choices":[{"delta":{"content":"x"}}]}']
    if change == "finished":
        frames = [
            b'data: {"choices":[{"delta":{"content":"x"},"finish_reason":"stop"}]}'
        ]
    if change == "empty":
        frames = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}']
        assert list(driver.interrupt(reader, frames, {})) == frames
    else:
        with pytest.raises(ValueError):
            list(driver.interrupt(reader, frames, {}))
    child.kill.assert_not_called()
    child.wait.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        dict(number=4),
        dict(empty_scope=False),
        dict(fresh_socket=False),
        dict(mask=False),
        dict(rows=[2048]),
        dict(disk_profile=False),
        dict(disk_profile=None),
    ],
)
def test_all_replacements_must_keep_the_same_policy(driver, change):
    rows = [
        dict(
            number=i,
            empty_scope=True,
            fresh_socket=True,
            mask=True,
            rows=[1024, 2048],
            disk_profile=True,
        )
        for i in range(1, 6)
    ]
    assert driver.validate(rows, 5) is True
    with pytest.raises(ValueError, match="Missing launch"):
        driver.validate(rows[:-1], 5)
    rows[4].update(change)
    with pytest.raises(ValueError, match="scope changed"):
        driver.validate(rows, 5)


def test_exit_ledger_replays_only_on_physical_host(driver):
    import metal_coverage

    folder = driver.ROOT / "docs/performance/experiments/mac16-adaptive-exit"
    (attempt,) = (folder / "attempts").glob("20261220T061427Z-06b782a4")
    result = driver.audit(attempt)
    assert result == driver.load(folder / "audit.json")
    assert result["exit_gate_pass"] and not result["product_qualified"]
    assert result["exact_recoveries"] == result["closed_errors"] == 4
    assert result["fresh_scopes"] == result["calibrated_launches"] == 5
    assert result["disk_profile"] is True
    (observed,) = [
        (
            cell["chip"],
            cell["ram_gib"],
            entry["simulated_ram"],
            entry["exit_gate_pass"],
        )
        for cell in metal_coverage.coverage()["catalog"]
        for entry in cell["fault_checks"]
        if entry["attempt"] == attempt.name
    ]
    assert observed == ("M2 Max", 96, True, True)
