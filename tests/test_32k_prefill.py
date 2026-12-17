"""Regression checks for private 32K prefill experiments."""

import os
from pathlib import Path

import pytest


@pytest.fixture
def probes(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import measure_32k_branch
    import measure_32k_qsa
    from experiments import build_32k_qsa

    return measure_32k_branch, measure_32k_qsa, build_32k_qsa


def test_specialization_keeps_small_queries_and_grid_in_sync(probes):
    _, _, builder = probes
    text = (builder.ROOT / "native/nanoattention/src/mega/exec.zig").read_text()
    result = builder.select_long_prefill(text)
    assert result.count("const wide_prompt = rows >= 128;") == 1
    assert (
        'if (wide_prompt) "mk_qsa_attn_sparse_prefill_4s_mma" else "mk_qsa_attn_sparse_prefill_gqa8_fast"'
        in result
    )
    assert "if (wide_prompt) 128 else 256;" in result
    assert "rows) * a.kv_heads * width, width);" in result
    with pytest.raises(ValueError, match="dispatch changed"):
        builder.select_long_prefill(result)
    with pytest.raises(ValueError, match="grid changed"):
        builder.select_long_prefill(
            text.replace("a.kv_heads * 256, 256);", "0, 0);")
        )


def test_short_probe_retains_the_record_and_exact_question(probes):
    _, qsa, _ = probes
    full, tools = qsa.fixture("agent")
    short, short_tools = qsa.short_fixture("agent")
    assert short_tools == tools and full[0] == short[0]
    assert (
        "CI-94217" in short[1]["content"]
        and "rule_0000" not in short[1]["content"]
    )
    marker = "End of snapshot."
    assert (
        short[1]["content"].split(marker)[1]
        == full[1]["content"].split(marker)[1]
    )


@pytest.mark.parametrize("kind", ("agent", "code"))
def test_edits_affect_only_one_unrelated_user_digit(probes, kind):
    branch, _, _ = probes
    first, tools = branch.branch_fixture(kind, False)
    edit, again = branch.branch_fixture(kind, True)
    assert tools == again
    assert first[0] == edit[0]
    assert (
        first[1]["content"].replace("amount > 1193", "amount > 2193")
        == edit[1]["content"]
    )
    assert first[1] != edit[1]
    assert "rule_0063.py" in first[0]["content"]
    assert "rule_0064.py" in first[1]["content"]


def test_only_our_readers_arguments_count(probes, monkeypatch):
    branch, _, _ = probes
    procs = f"123 {os.getpid()} test launcher\n456 123 /private/llama-server\n789 1 /another/llama-server"

    def ps(args, **kwargs):
        if "-axo" in args:
            return procs
        assert args[args.index("-p") + 1] == "456"
        return "llama-server --ctx-checkpoints 2 --ctx-size 32768"

    monkeypatch.setattr(branch.subprocess, "check_output", ps)
    branch.verify_worker(2)
    with pytest.raises(RuntimeError, match="settings not observed"):
        branch.verify_worker(4)
    procs = "789 1 /another/llama-server"
    with pytest.raises(RuntimeError, match="Expected one reader"):
        branch.verify_worker(2)


def test_branch_comparison_rejects_lost_tasks_or_false_savings(
    probes, monkeypatch
):
    import check_32k_branch as checker

    host = dict(chip="Apple M2 Max", gpu_cores=38, ram_bytes=96 << 30)
    arms = [dict(states=s) for s in (2, 4)]
    data = dict(schema="evoninfer.32k-branch.v1", host=host, arms=arms)
    with pytest.raises(ValueError, match="Wrong host"):
        checker.compare(data | {"arms": arms[:1]})
    arms[0]["metrics"] = (210, [(40, 3500), (42, 3500)])
    arms[1]["metrics"] = (130, [(2, 26700), (2, 26701)])
    monkeypatch.setattr(checker, "grade_arm", lambda arm: arm["metrics"])
    assert checker.compare(data)["edited_prefill_s"] == [82, 4]
    for bad in [
        (211, [(2, 26700), (2, 26701)]),
        (130, [(40, 26700), (2, 26701)]),
        (130, [(35, 26700), (35, 26701)]),
        (130, [(2, 24000), (2, 26701)]),
    ]:
        arms[1]["metrics"] = bad
        with pytest.raises(ValueError, match="No qualifying"):
            checker.compare(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("isolated", 1),
        ("prompt", 8192),
        ("guard", 12 << 30),
        ("receipt", "wrong"),
        ("persistent_prefix", False),
        ("verified_process", False),
    ],
)
def test_branch_regrades_isolation_guard_and_receipts(probes, field, value):
    import check_32k_branch as checker

    path = Path(__file__).resolve().parents[1] / (
        "docs/performance/experiments/qwen-32k-branch/attempts/"
        "20261217T154000Z-5b8e4054/cases.json"
    )
    arm = checker.load(path)["arms"][1]
    checker.grade_arm(arm)
    if field == "isolated":
        arm["cases"][-1]["calls"][0]["cached"] = value
    elif field == "guard":
        arm["guard"]["peak_bytes"] = value
    elif field == "receipt":
        arm["cases"][1]["calls"][-1]["answer"] = value
    elif field == "prompt":
        arm["cases"][1]["calls"][0]["prompt"] = value
    elif field == "persistent_prefix":
        arm["startup"]["active"][field] = value
    else:
        arm[field] = value
    with pytest.raises(ValueError):
        checker.grade_arm(arm)
