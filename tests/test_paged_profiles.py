"""Product selection, memory admission and private checkpoint regression tests."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evoninfer import (
    config,
    model_files,
    paged_model,
    setup_plan,
    setup_runtime,
)
from evoninfer.connection import Connection
from evoninfer.engine import gguf
from evoninfer.store import Store


def host(size=32, gpu=10):
    return dict(
        arch="arm64",
        chip="Apple M3",
        os="macOS 26.1",
        ram_bytes=size << 30,
        gpu_cores=gpu,
    )


@pytest.fixture
def wizard(monkeypatch, tmp_path):
    monkeypatch.setenv("EVONINFER_HOME", str(tmp_path))
    monkeypatch.setattr(setup_runtime, "occupied", lambda port: False)
    monkeypatch.setattr(setup_plan.memory, "pressure", lambda: 1)
    store = Store()
    conn = Connection("http://127.0.0.1:18767/v1", "x" * 32)

    def choose(size, *, gpu=10, sparse=True, adaptive=None, **request):
        monkeypatch.setattr(
            setup_plan.hardware, "identity", lambda: host(size, gpu)
        )
        monkeypatch.setattr(
            setup_runtime,
            "installation",
            lambda: dict(
                available=True,
                gguf_available=True,
                reader_features=dict(compact=True, prefill=True, feedback=True),
                sparse_rows=sparse,
                adaptive_mma=adaptive,
                minimum="15.0",
                dependencies=False,
            ),
        )
        facts = setup_plan.overview(store)
        return facts, setup_plan.review(store, conn, request, facts)

    return choose


@pytest.mark.parametrize(
    ("size", "variant", "context", "draft"),
    [
        (16, paged_model.VARIANT, 16384, False),
        (32, paged_model.BALANCED, 16384, False),
        (64, "MLX Q4", 32768, True),
        (96, "MLX Q4", 65536, True),
    ],
)
def test_four_physical_tiers(wizard, size, variant, context, draft):
    facts, plan = wizard(size)
    assert facts["recommended"] == variant
    assert plan["choice"]["variant"] == variant
    assert plan["budget"] == (size * 3 // 4) << 30
    assert plan["choice"]["context"] == context
    assert plan["choice"]["draft"] is draft
    assert plan["choice"]["slots"] == 1
    assert not plan["blocks"]
    assert plan["paged"] is (size < 64)
    assert ("Splash PLE 64 MiB" in plan["kernel"]) is (size < 64)


def test_host_and_installed_reader_gate_new_precisions(wizard):
    for options in (dict(gpu=0), dict(sparse=False)):
        facts, plan = wizard(32, **options)
        assert facts["paged_variants"] == [paged_model.VARIANT]
        assert not plan["blocks"] and "Splash" not in plan["kernel"]
    assert "CPU" in wizard(16, gpu=0)[1]["kernel"]
    assert "CPU" in wizard(16, kernel="cpu")[1]["kernel"]
    assert (
        wizard(32, total_mib=12 * 1024)[1]["suggested"]["recommended"]
        == paged_model.VARIANT
    )
    assert wizard(32, variant="GGUF UD-Q4_K_M", intent="serve")[1]["blocks"]
    assert wizard(16, variant=paged_model.BALANCED, intent="serve")[1]["blocks"]
    with pytest.raises(ValueError, match="DFlash2"):
        wizard(16, draft=True)


def test_offline_tool_scores_are_bound_to_the_reader_target_and_draft(wizard):
    for size, passed, delta in (
        (16, 22, 4),
        (32, 19, -8),
        (64, 22, 4),
        (96, 22, 4),
    ):
        score = wizard(size)[1]["tool_reference"]
        assert score["chip"] == "Apple M2 Max" and score["ram"] == 96
        assert (score["count"], score["passed"], score["delta"]) == (
            25,
            passed,
            delta,
        )
        assert (
            score["passed"] - score["q4"]
            == score["recoveries"] - score["regressions"]
        )
    target = wizard(64, draft=False)[1]
    assert target["tool_reference"]["passed"] == 21
    assert (
        len(target["snapshots"]) == 1 and target["choice"]["context"] == 32768
    )
    assert wizard(32, draft=True)[1]["tool_reference"] is None
    assert wizard(16, kernel="cpu")[1]["tool_reference"] is None
    assert wizard(16, sparse=False)[1]["tool_reference"] is None
    assert wizard(96, agent_profile="throughput")[1]["tool_reference"] is None


def test_gguf_draft_has_its_own_lock_and_cost(wizard):
    _, target = wizard(32)
    _, pair = wizard(32, draft=True)
    draft = model_files.catalog()[paged_model.DRAFT]
    assert not pair["blocks"] and len(pair["snapshots"]) == 2
    assert pair["snapshots"][1]["revision"] == draft["revision"]
    assert (
        pair["weights"] - target["weights"]
        == draft["files"][0]["size"]
        == 801484032
    )
    assert target["launch_fingerprint"] != pair["launch_fingerprint"]
    with pytest.raises(ValueError, match="throughput"):
        wizard(32, draft=True, agent_profile="throughput")


def test_product_command_matches_the_reviewed_batch_and_draft_shapes():
    base = gguf.worker_command("worker", "first.gguf", "sock", 16384)
    for size, variant, draft, ubatch in (
        (16, paged_model.VARIANT, None, "512"),
        (32, paged_model.BALANCED, None, "256"),
        (32, paged_model.BALANCED, Path("draft.gguf"), "256"),
    ):
        reader = paged_model.reader(
            host(size), size * 3 // 4 << 30, variant, sparse=True, draft=draft
        )
        args = reader.configure(base)
        assert reader.row_mib == 64
        for flag, value in (
            ("--device", "MTL0"),
            ("--n-gpu-layers", "999"),
            ("--batch-size", "512"),
            ("--ubatch-size", ubatch),
            ("--cache-ram", "0"),
            ("--parallel", "1"),
            ("--ctx-checkpoints", "2"),
        ):
            assert args[args.index(flag) + 1] == value
        assert "--cpu-moe" not in args and "--offline" in args
        assert ("draft-dflash2" in args) == bool(draft)
        assert args.count("q8_0") == (2 if draft else 0)
        if draft:
            assert args[args.index("--spec-draft-model") + 1] == "draft.gguf"
            assert args[args.index("--spec-draft-n-max") + 1] == "7"
    assert "--cpu-moe" in base
    assert (
        paged_model.reader(
            host(16), 12 << 30, paged_model.VARIANT, sparse=True, cpu=True
        ).configure(base)
        == base
    )


def test_reader_rejects_incompatible_requests_before_spawn():
    for size, limit, variant, options in [
        (16, 13, paged_model.VARIANT, {}),
        (16, 12, paged_model.BALANCED, {}),
        (32, 24, paged_model.BALANCED, dict(cpu=True)),
        (32, 24, paged_model.BALANCED, dict(sparse=False)),
        (16, 12, paged_model.VARIANT, dict(draft=Path("draft.gguf"))),
        (32, 24, "GGUF UD-Q4_K_M", {}),
    ]:
        with pytest.raises(ValueError):
            paged_model.reader(
                host(size), limit << 30, variant, **({"sparse": True} | options)
            )


def test_last_complete_turn_only_reuses_same_key_user_and_conversation(
    monkeypatch,
):
    monkeypatch.setattr(gguf, "FusedGate", lambda _: None)
    engine = gguf.GgufBackend(
        sys.executable,
        "model",
        dict(context=16384, max_tokens=4096, slots=1, effort="off"),
        12 << 30,
    )
    worker = SimpleNamespace(
        socket="private",
        prefix_scope=None,
        json=lambda *_: dict(prompt="", tokens=[1]),
    )
    monkeypatch.setattr(engine, "worker", lambda: worker)
    flags = []

    class Transport:
        def request(self, method, path, body, headers):
            flags.append(json.loads(body)["cache_prompt"])

        def getresponse(self):
            return SimpleNamespace(status=200)

        def close(self):
            pass

    monkeypatch.setattr(gguf, "LocalConnection", lambda *_: Transport())
    monkeypatch.setattr(gguf, "collect", lambda *_: {"ok": True})

    def send(key="one", user="alice", question="read", extra=False):
        messages = [dict(role="user", content=question)]
        if extra:
            messages += [
                dict(role="assistant", content="done"),
                dict(role="user", content="again"),
            ]
        payload = dict(
            model=config.MODEL,
            user=user,
            messages=messages,
            max_tokens=32,
            temperature=0,
        )
        return engine.execute(engine.prepare_scoped(payload, key))

    send()
    send(extra=True)
    send("two")
    send("two", "bob")
    send("two", "bob", "list")
    with monkeypatch.context() as patch:

        def interrupt(*_):
            raise OSError("stream interrupted")

        patch.setattr(gguf, "collect", interrupt)
        with pytest.raises(OSError):
            send("two", "bob", "list")
    send("two", "bob", "list")
    assert flags == [False, True, False, False, False, True, False]


@pytest.mark.parametrize("size", [16, 32])
def test_tuned_prompt_batch_requires_supported_metal_path(wizard, size):
    facts, plan = wizard(size, prompt_batch=128)
    assert not plan["blocks"] and plan["choice"]["prompt_batch"] == 128
    assert plan["tool_reference"] is None
    reader = paged_model.reader(
        facts["host"],
        plan["budget"],
        plan["choice"]["variant"],
        sparse=True,
        prompt_batch=128,
    )
    flags = reader.configure(
        [
            "--device",
            "cpu",
            "--n-gpu-layers",
            "0",
            "--cpu-moe",
            "--batch-size",
            "64",
            "--ubatch-size",
            "64",
        ]
    )
    assert flags[flags.index("--ubatch-size") + 1] == "128"
    assert wizard(16, prompt_batch=128, kernel="cpu")[1]["blocks"]
    assert wizard(16, prompt_batch=128, sparse=False)[1]["blocks"]
    with pytest.raises(ValueError, match="microbatch"):
        wizard(16, prompt_batch=512)


def test_agent_prefix_is_scoped_to_credential_user_namespace_and_instructions():
    def scope(
        ticket="123", caller="one", user="alice", key="project", system="review"
    ):
        return gguf.prefix_scope(
            dict(
                user=user,
                prompt_cache_key=key,
                messages=[
                    dict(role="system", content=system),
                    dict(role="user", content=ticket),
                ],
            ),
            caller,
        )

    assert scope() == scope("456")
    assert scope(key=None) != scope("456", key=None)
    assert scope() != scope(key=None)
    assert scope() != scope(user="bob")
    assert scope() != scope(caller="two")
    assert scope() != scope(caller=None)
    assert scope() != scope(key="other project")
    assert scope() != scope(system="different task")


def test_gguf_agent_anchor_stays_private_and_clears_on_failure(monkeypatch):
    monkeypatch.setattr(gguf, "FusedGate", lambda _: None)
    engine = gguf.GgufBackend(
        sys.executable,
        "model",
        dict(context=16384, max_tokens=4096, slots=1, effort="off"),
        12 << 30,
    )
    worker = SimpleNamespace(
        socket="private",
        prefix_scope=None,
        json=lambda *_: dict(prompt="", tokens=[1]),
    )
    monkeypatch.setattr(engine, "worker", lambda: worker)
    sent = []

    class Transport:
        def request(self, method, path, body, headers):
            sent.append(json.loads(body))

        def getresponse(self):
            return SimpleNamespace(status=200)

        def close(self):
            pass

    monkeypatch.setattr(gguf, "LocalConnection", lambda *_: Transport())
    monkeypatch.setattr(gguf, "collect", lambda *_: {"ok": True})

    def send(ticket, key="private-namespace", identity="A"):
        payload = dict(
            messages=[dict(role="user", content=ticket)],
            prompt_cache_key=key,
            max_tokens=32,
        )
        engine.execute(engine.prepare_scoped(payload, identity))

    send("Q-1")
    send("Q-2")
    send("Q-2", identity="B")
    with monkeypatch.context() as patch:

        def fail(*_):
            raise OSError("failed stream")

        patch.setattr(gguf, "collect", fail)
        with pytest.raises(OSError):
            send("Q-3", identity="B")
    send("Q-3", identity="B")
    assert [x["cache_prompt"] for x in sent] == [
        False,
        True,
        False,
        True,
        False,
    ]
    assert all(x["evon_agent_anchor"] for x in sent)
    assert "private-namespace" not in json.dumps(sent)
    send("Q-3", key=None)
    assert "evon_agent_anchor" not in sent[-1] and not sent[-1]["cache_prompt"]


def test_reviewed_prefill_and_experimental_selection(wizard):
    _, default = wizard(16)
    assert default["prefill"] == dict(
        persist=True, compact=True, join_tail=True, fused=False
    )
    _, standard = wizard(16, kernel="standard")
    assert not any(standard["prefill"].values())
    _, feedback = wizard(16, kernel="recirculation")
    assert "Recirculation" in feedback["kernel"]
    assert feedback["experimental"] and not feedback["blocks"]
    assert feedback["tool_reference"] is None
    assert not any(feedback["prefill"].values())
    assert (
        len({p["launch_fingerprint"] for p in (default, standard, feedback)})
        == 3
    )
    for size in (32, 64, 96):
        with pytest.raises(ValueError, match="Recirculation"):
            wizard(size, kernel="recirculation")
    assert wizard(16, kernel="recirculation", prompt_batch=128)[1]["blocks"]
    for options in (dict(gpu=0), dict(sparse=False), dict(intent="download")):
        with pytest.raises(ValueError, match="Recirculation"):
            wizard(16, kernel="recirculation", **options)


@pytest.mark.parametrize("size", [16, 18, 24, 32, 64, 96])
def test_prefill_uses_installed_ram_not_worker_limit(size, monkeypatch):
    for key in ("PREFIX", "COMPACT", "JOIN_TAIL", "FUSED_GATE", "EXPERT_MIB"):
        monkeypatch.setenv(
            "EVONINFER_GGUF_" + key, "1" if key == "FUSED_GATE" else "0"
        )
    features = dict(prefill=True, compact=True, feedback=True)
    selected = paged_model.reader(
        host(size), 12 << 30, paged_model.VARIANT, sparse=True
    )
    assert selected.microbatch == 512
    auto = paged_model.prefill_policy(selected, features, 512)
    assert auto.persist == auto.join_tail == auto.compact == (size == 16)
    assert not auto.fused
    disabled = paged_model.prefill_policy(selected, features, 0)
    assert not disabled.persist and disabled.compact == auto.compact
    assert not paged_model.prefill_policy(selected, {}, 512).join_tail
    fallback = paged_model.prefill_policy(selected, {"prefill": True}, 512)
    assert fallback.join_tail == auto.join_tail and not fallback.compact


@pytest.mark.parametrize("size", [16, 32, 64, 96])
def test_bare_serve_resolves_the_reviewed_offline_profile(
    size, wizard, monkeypatch
):
    from evoninfer import cli

    for name in ("NANO_TARGET_DIR", "NANO_DRAFT_DIR"):
        monkeypatch.delenv(name, raising=False)
    facts, plan = wizard(size)
    paths = []

    def snapshot(store, variant, library):
        paths.append(variant)
        return Path("/offline") / variant

    monkeypatch.setattr(model_files, "verified_local_snapshot", snapshot)
    selected = {}

    def launch(args):
        cli._select_local_profile(args, Store())
        selected.update(vars(args))

    monkeypatch.setattr(cli, "_inference", launch)
    cli.main(["serve"])
    expected = facts["hardware_profile"]
    assert paths == [expected["variant"]] + (["DFlash2"] if size >= 64 else [])
    assert selected["context"] == plan["choice"]["context"]
    assert selected["slots"] == 1 and not selected["gguf_recirculation"]
    if size < 64:
        assert selected["gguf_variant"] == expected["variant"]
    else:
        assert not selected["no_draft"]


@pytest.mark.parametrize("mode", ["missing", "corrupt", "disabled"])
def test_64_gib_offline_draft_policy(mode, wizard, monkeypatch, capsys):
    from evoninfer import cli

    wizard(64)
    for key in ("NANO_TARGET_DIR", "NANO_DRAFT_DIR"):
        monkeypatch.delenv(key, raising=False)
    paths = []

    def snapshot(store, name, library):
        paths.append(name)
        if name == "DFlash2":
            if mode == "missing":
                raise model_files.MissingSnapshot("missing")
            raise ValueError("bad digest")
        return Path("/offline") / name

    def launch(args):
        cli._select_local_profile(args, Store())
        assert args.no_draft and args.context == 32768
        assert args.verified_snapshots == ["MLX Q4"]
        assert getattr(args, "draft_missing", False) == (mode == "missing")

    monkeypatch.setattr(model_files, "verified_local_snapshot", snapshot)
    monkeypatch.setattr(cli, "_inference", launch)
    if mode == "corrupt":
        assert cli.main(["serve"]) == 2
        assert "bad digest" in capsys.readouterr().err
    else:
        cli.main(["serve", "--no-draft"] if mode == "disabled" else ["serve"])
    assert paths == (
        ["MLX Q4"] if mode == "disabled" else ["MLX Q4", "DFlash2"]
    )


@pytest.mark.parametrize(
    "mode,width,states", [("branch-32k", 512, 4), ("cold-32k", 2048, 2)]
)
def test_long_window_has_a_narrow_admission_path(
    monkeypatch, mode, width, states
):
    monkeypatch.setattr(gguf, "FusedGate", lambda _: None)
    features = dict(prefill=True, compact=True)
    monkeypatch.setattr(paged_model, "capabilities", lambda _: features)
    pilot = paged_model.reader(
        host(16),
        12 << 30,
        paged_model.VARIANT,
        sparse=True,
        prefill=mode,
    )
    ordinary = paged_model.reader(
        host(16), 12 << 30, paged_model.VARIANT, sparse=True
    )
    profile = dict(context=32768, max_tokens=4096, slots=1, effort="low")

    def backend(reader, limit=12, **overrides):
        return gguf.GgufBackend(
            sys.executable, "model", profile | overrides, limit << 30, reader
        )

    assert paged_model.MAX_CONTEXT == 16384
    for other in (ordinary, None):
        with pytest.raises(ValueError, match="16,384"):
            backend(other)
    for opts in (
        dict(context=16384),
        dict(context=32769),
        dict(slots=2),
        dict(limit=11),
    ):
        with pytest.raises(ValueError):
            backend(pilot, **opts)
    engine = backend(pilot)
    assert engine.compact and engine.join_tail and not engine.store
    assert engine.context == 32768 and engine.limit == 12 << 30
    base = gguf.worker_command("worker", "model", "sock", engine.context)
    args = pilot.configure(base)
    for flag, value in (
        ("--ctx-checkpoints", str(states)),
        ("--checkpoint-min-step", "512"),
        ("--ctx-size", "32768"),
        ("--batch-size", str(width)),
        ("--ubatch-size", str(width)),
        ("--parallel", "1"),
        ("--cache-ram", "0"),
    ):
        assert args[args.index(flag) + 1] == value
    assert base[base.index("--ctx-checkpoints") + 1] == "2"
    for options in (dict(cpu=True), dict(sparse=False), dict(prompt_batch=256)):
        incompatible = paged_model.reader(
            host(16),
            12 << 30,
            paged_model.VARIANT,
            prefill=mode,
            **({"sparse": True} | options),
        )
        with pytest.raises(ValueError, match=mode):
            backend(incompatible)
    features["compact"] = False
    with pytest.raises(ValueError, match=mode):
        backend(pilot)


@pytest.mark.parametrize("mode", ["branch-32k", "cold-32k"])
def test_long_mode_is_explicit_and_respects_conflicting_flags(
    wizard, monkeypatch, mode
):
    from evoninfer import cli

    wizard(96)
    for key in ("NANO_TARGET_DIR", "NANO_DRAFT_DIR"):
        monkeypatch.delenv(key, raising=False)
    paths = []

    def snapshot(store, variant, library):
        paths.append(variant)
        return Path("/offline") / variant

    monkeypatch.setattr(model_files, "verified_local_snapshot", snapshot)
    seen = []

    def launch(args):
        cli._select_local_profile(args, Store())
        seen.append(args)

    monkeypatch.setattr(cli, "_inference", launch)
    flags = ["serve", "--gguf-prefill", mode, "--total-mib", "12288"]
    # A tight budget alone must not silently downgrade a high-memory Mac.
    assert cli.main(["serve", "--total-mib", "12288"]) == 2
    assert cli.main(flags) == 0
    assert paths == [paged_model.VARIANT]
    assert (seen[0].context, seen[0].slots) == (32768, 1)
    for bad in (
        ["--slots", "2"],
        ["--context", "16384"],
        ["--gguf-cpu"],
        ["--gguf-variant", paged_model.BALANCED],
        ["--gguf-prompt-batch", "128"],
        ["--gguf-draft", "elsewhere"],
        ["--total-mib", "11264"],
        ["--total-mib", "95232"],
    ):
        assert cli.main(flags + bad) == 2
    for options in (dict(gpu=0), dict(sparse=False)):
        wizard(16, **options)
        assert cli.main(flags) == 2
    assert len(seen) == 1
    assert paths == [paged_model.VARIANT]


@pytest.mark.parametrize(
    "mode,width", [("iq2-32k", 256), ("iq2-cold-32k", 2048)]
)
def test_iq2_32k_requires_the_reviewed_reader(monkeypatch, mode, width):
    monkeypatch.setattr(gguf, "FusedGate", lambda _: None)

    def make_reader(size=32, limit=24, **options):
        return paged_model.reader(
            host(size),
            limit << 30,
            paged_model.BALANCED,
            sparse=True,
            prefill=mode,
            **options,
        )

    reader = make_reader()
    assert (reader.microbatch, reader.row_mib, reader.checkpoints) == (
        width,
        64,
        2,
    )
    policy = paged_model.prefill_policy(reader, {}, 4096)
    assert policy == paged_model.Prefill(False, False, False, False)
    backend = gguf.GgufBackend(
        sys.executable,
        "model",
        dict(context=32768, max_tokens=4096, slots=1, effort="off"),
        24 << 30,
        reader,
    )
    assert backend.context == 32768
    assert not backend.compact and not backend.prefix_requested
    for invalid in (
        dict(limit=23),
        dict(limit=25),
        dict(size=24),
        dict(cpu=True),
        dict(prompt_batch=128),
        dict(draft=Path("draft.gguf")),
        dict(recirculation=True),
    ):
        with pytest.raises(ValueError):
            make_reader(**invalid)


@pytest.mark.parametrize("mode", ["iq2-32k", "iq2-cold-32k"])
def test_iq2_32k_launch_is_explicit(wizard, monkeypatch, mode):
    from evoninfer import cli

    wizard(32)
    for key in ("NANO_TARGET_DIR", "NANO_DRAFT_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        model_files,
        "verified_local_snapshot",
        lambda store, variant, library: Path("/verified") / variant,
    )
    seen = []

    def launch(args):
        cli._select_local_profile(args, Store())
        seen.append(args)

    monkeypatch.setattr(cli, "_inference", launch)
    flags = ["serve", "--gguf-prefill", mode, "--total-mib", "24576"]
    assert cli.main(flags) == 0
    assert seen[0].gguf_variant == paged_model.BALANCED
    assert (seen[0].context, seen[0].slots) == (32768, 1)
    for bad in (
        ["--slots", "2"],
        ["--context", "16384"],
        ["--gguf-cpu"],
        ["--gguf-variant", paged_model.VARIANT],
        ["--gguf-draft", "elsewhere"],
        ["--total-mib", "23552"],
        ["--total-mib", "25600"],
    ):
        assert cli.main(flags + bad) == 2
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("size", "workload", "mode", "context", "slots", "draft"),
    [
        (16, "repo", "cold-32k", 32768, 1, False),
        (16, "edit", "branch-32k", 32768, 1, False),
        (32, "repo", "iq2-cold-32k", 32768, 1, False),
        (32, "long", "iq2-32k", 32768, 1, False),
        (64, "agent", "auto", 32768, 1, True),
        (64, "repo", "auto", 32768, 1, False),
        (96, "agent", "auto", 65536, 1, True),
        (96, "parallel", "auto", 16384, 4, True),
    ],
)
def test_use_case_survives_review_and_service_launch(
    wizard, monkeypatch, size, workload, mode, context, slots, draft
):
    from evoninfer.setup import Setup

    _, plan = wizard(size, workload=workload)
    card = next(
        c for c in plan["scenarios"] if c["recipe"]["workload"] == workload
    )
    assert plan["use_case"] == card["title"]
    assert card["example"] and card["description"] and not card["unavailable"]
    assert bool(card["reference"]) == (workload != "parallel")
    assert not plan["blocks"]
    assert wizard(size, **card["recipe"])[1]["choice"] == plan["choice"]
    assert wizard(size, **plan["choice"])[1]["token"] == plan["token"]
    assert plan["choice"]["kernel"] == mode
    runtime = setup_runtime.installation()
    monkeypatch.setattr(
        setup_runtime,
        "installation",
        lambda: dict(runtime, command=["evoninfer"], env={}),
    )
    captured = []
    service = Setup(Store(), None)
    service.background = SimpleNamespace(
        status=lambda: {"enabled": True}, start=captured.append
    )
    service._launch(plan, [Path("/target"), Path("/draft")], "test")
    args = captured[0]["args"]
    assert args[args.index("--context") + 1] == str(context)
    assert args[args.index("--slots") + 1] == str(slots)
    assert ("--no-draft" not in args) == draft
    if mode != "auto":
        assert args[args.index("--gguf-prefill") + 1] == mode
        assert plan["experimental"]
        assert plan["tool_reference"] is None


def test_use_case_requires_reader_and_matching_limits(wizard):
    for options in (dict(gpu=0), dict(sparse=False), dict(total_mib=13 * 1024)):
        plan = wizard(16, **options)[1]
        assert all(
            c["unavailable"] and not c["reference"]
            for c in plan["scenarios"][1:]
        )
        with pytest.raises(ValueError, match="12 GiB|Metal reader"):
            wizard(16, workload="repo", **options)
    for overrides in (dict(slots=2), dict(context=16384)):
        assert wizard(16, kernel="branch-32k", **overrides)[1][
            "admission_blocks"
        ]
    for overrides in (
        dict(draft=True),
        dict(prompt_batch=128),
        dict(intent="download"),
        dict(variant=paged_model.VARIANT),
    ):
        with pytest.raises(ValueError, match="matching 32K"):
            wizard(32, kernel="iq2-cold-32k", **overrides)
    assert wizard(16, intent="download")[1]["scenarios"] == []
    assert wizard(16, intent="verify")[1]["scenarios"] == []


def test_scenario_timings_match_reviewed_workloads(wizard):
    """Check the displayed intervals against their own frozen source cases."""
    base = Path(__file__).resolve().parents[1] / "docs/performance/experiments"

    def ledger(study, attempt):
        path = base / study / "attempts" / attempt / "cases.json"
        return json.loads(path.read_text())

    def timing(size, workload, *measurements):
        plan = wizard(size, workload=workload)[1]
        card = next(
            c for c in plan["scenarios"] if c["title"] == plan["use_case"]
        )
        for measured in measurements:
            assert f"{measured:.2f}" in card["reference"]

    for attempt in ("20261217T120713Z-de99fcee", "20261217T121110Z-ced84d82"):
        runs = ledger("qwen-prefill-compact", attempt)["arms"]
        compact = [r for r in runs if r["arm"] == "prefix-compact"]
        assert len(compact) == 2 and all(r["passed"] for r in compact)
        tokens = sum(
            c["output_tokens"]
            for r in compact
            for c in r["calls"]
            if c["step"] != "other_key"
        )
        timing(16, "agent", tokens / sum(r["elapsed"] for r in compact))

    matrix = ledger("mac-matrix-quality", "20261216T103935Z-41a8164c")[
        "profiles"
    ]
    timing(32, "agent", sum(c["job_seconds"] for c in matrix["iq2"]["cases"]))
    reports = [c["calls"][-1] for c in matrix["q4-draft"]["cases"]]
    assert all(c["step"] == "report" for c in reports)
    timing(
        96,
        "agent",
        sum(c["output_tokens"] for c in reports)
        / sum(c["decode_seconds"] for c in reports),
    )

    for study, attempt in (
        ("qwen-thin-tail-screen", "20261218T062004Z-86490fd8"),
        ("qwen-thin-iq2-reverse", "20261218T063807Z-e3a7f30f"),
    ):
        for run in ledger(study, attempt)["arms"]:
            if run["variant"] != "base":
                continue
            for case in run["cases"]:
                first = case["calls"][0]
                if run["width"] == 2048 and case["kind"] == "code":
                    timing(run["tier"], "repo", first["prefill_s"])
                if run["width"] == 256 and case["kind"] == "agent":
                    timing(32, "long", first["prefill_s"])

    branches = ledger("qwen-32k-branch", "20261217T154000Z-5b8e4054")["arms"]
    for run in branches:
        if run["states"] == 4:
            for case in run["cases"]:
                if case["kind"] == "code" and case["phase"] in (
                    "initial",
                    "edited",
                ):
                    timing(16, "edit", case["calls"][0]["prefill_s"])

    mlx = ledger("qwen-iq2-spacing-matrix", "20261217T202230Z-572d3099")["arms"]
    for run in mlx:
        if run["tier"] == 64:
            kind, workload = (
                ("code", "repo") if run["control"] else ("agent", "agent")
            )
            calls = next(c["calls"] for c in run["cases"] if c["kind"] == kind)
            timing(
                64,
                workload,
                calls[0]["prefill_s"],
                sum(c["wall_s"] for c in calls[1:]),
            )


def test_saved_iq2_profile_has_actionable_32gb_admission_codes(
    wizard, monkeypatch
):
    request = dict(variant=paged_model.BALANCED, intent="serve")
    for options, code in (
        ({"gpu": None}, 6),
        ({"sparse": False}, 4),
        ({"total_mib": 12 * 1024}, 5),
    ):
        _, plan = wizard(32, **request, **options)
        assert plan["block_codes"][0] == f"EVON-SRV-{code:03d}"
    monkeypatch.setattr(setup_runtime, "occupied", lambda port: True)
    monkeypatch.setattr(setup_plan.memory, "pressure", lambda: 4)
    _, plan = wizard(32, **request)
    assert plan["block_codes"] == ["EVON-SRV-007", "EVON-SRV-008"]


def test_adaptive_preview_is_bound_to_the_reviewed_reader(wizard):
    options = dict(kernel="auto", context=32768)
    original = wizard(16, **options)[1]
    assert original["blocks"]
    _, plan = wizard(16, adaptive="a" * 64, **options)
    assert not plan["blocks"]
    assert plan["choice"]["kernel"] == paged_model.COLD_MODE
    assert any("1,024 and 2,048" in note for note in plan["notes"])
    replay = wizard(16, adaptive="a" * 64, **plan["choice"])[1]
    changed = wizard(16, adaptive="b" * 64, **options)[1]
    for field in ("token", "launch_fingerprint"):
        assert plan[field] == replay[field]
        assert plan[field] != changed[field]
    for override in (
        dict(kernel="standard"),
        dict(slots=2),
        dict(prompt_batch=128),
    ):
        manual = wizard(16, adaptive="a" * 64, **(options | override))[1]
        assert manual["blocks"]
        assert manual["choice"]["kernel"] != paged_model.COLD_MODE
    assert (
        wizard(16, adaptive="a" * 64, workload="edit", **options)[1]["choice"][
            "kernel"
        ]
        == paged_model.BRANCH_MODE
    )
    balanced = wizard(32, adaptive="a" * 64, **options)[1]
    assert balanced["choice"]["kernel"] == paged_model.IQ2_COLD_MODE
    assert not any("1,024 and 2,048" in note for note in balanced["notes"])
    for size in (16, 32, 64, 96):
        default = wizard(size)[1]
        staged = wizard(size, adaptive="a" * 64)[1]
        assert default["launch_fingerprint"] == staged["launch_fingerprint"]


def test_setup_ignores_missing_or_invalid_calibration_manifests(tmp_path):
    from evoninfer.engine import metal_route

    reader = tmp_path / "llama-server"
    marker = tmp_path / metal_route.MARKER
    assert setup_runtime._adaptive_identity(reader) is None
    for raw in (b"[]", b"{", b" " * 4096, b"{}"):
        marker.write_bytes(raw)
        assert setup_runtime._adaptive_identity(reader) is None
    marker.write_text(
        json.dumps(
            dict(
                shader=metal_route.SHADER,
                assets=dict.fromkeys(metal_route.ASSETS, "a" * 64),
            )
        )
    )
    assert len(setup_runtime._adaptive_identity(reader)) == 64
    marker.rename(reader)
    marker.symlink_to(reader)
    assert setup_runtime._adaptive_identity(reader) is None
