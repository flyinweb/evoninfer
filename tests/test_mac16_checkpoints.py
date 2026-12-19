"""Protect the AX-02 trace format and fork identity without loading a model."""

from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_mac16_checkpoints

    return measure_mac16_checkpoints


def test_checkpoints(probe):
    assert probe.parse("27777 -1 0 -1 0")["common"] == -1
    row = probe.parse(
        "27777 25000 25000 10661 10661 10661:10660:10660 27265:27264:27264"
    )
    assert row["selected"] == 10661 and row["eligible"] - row["past"] == 14339
    for line in (
        "27777 25000 25000 101 101",
        "27777 25000 26000 -1 0",
        "27777 -1 0 -1 100",
        "27777 25000 25000 -1 22 123:4:2",
    ):
        with pytest.raises(ValueError):
            probe.parse(line)


@pytest.mark.parametrize(
    "kind,old,new",
    [("agent", "CI-84271", "CI-94217"), ("code", "8275", "5364")],
)
def test_forks(probe, kind, old, new):
    seed, repeat, fork, restart, rotated = [
        probe.fixture(kind, p) for p in probe.PHASES
    ]
    assert seed == repeat and fork == restart == rotated
    assert seed[1] == fork[1] and seed[0][0] == fork[0][0]
    user = seed[0][1]["content"]
    assert (
        user.count(old) == 1 and user.replace(old, new) == fork[0][1]["content"]
    )


def test_replay_and_isolation_evidence(probe):
    import check_mac16_checkpoints as audit

    path = probe.STUDY / "attempts/20261219T084822Z-6279d3f7"
    result = audit.audit(path)
    assert result["complete_grades"] and result["placement_candidate"]
    assert [r["eligible_replayed"] for r in result["workloads"].values()] == [
        15072,
        15087,
    ]
    rows = audit.load(path / "cases.json")["cases"]
    rows[-1]["revoked_status"] = 200
    with pytest.raises(ValueError, match="Revocation"):
        audit.summarize(rows)
    rows[-1]["revoked_status"] = 401
    rows[2]["calls"][0]["cached"] += 1
    with pytest.raises(ValueError, match="Native and API"):
        audit.summarize(rows)


def test_candidate_has_to_preserve_reuse_and_isolation(probe):
    import check_mac16_interior as trial

    path = trial.STUDY / "attempts/20261219T085729Z-bacfdb14"
    result = trial.check(path)
    decision = result["decision"]
    assert decision["broader_trial"]
    assert [r["recovered_tokens"] for r in decision["workloads"].values()] == [
        12288,
        12800,
    ]
    control = trial.audit(trial.CONTROL)
    candidate = result["candidate"]
    jobs = candidate["workloads"]["agent"]["jobs"]
    for phase in ("restart", "repeat"):
        event = jobs[phase]["admission"]
        event["past"] -= 1
        assert not trial.compare(control, candidate)["broader_trial"]
        event["past"] += 1
    candidate["complete_grades"] = False
    assert not trial.compare(control, candidate)["broader_trial"]
    candidate["complete_grades"] = True
    jobs["fork"]["wall_s"] = control["workloads"]["agent"]["jobs"]["fork"][
        "wall_s"
    ]
    assert not trial.compare(control, candidate)["broader_trial"]
