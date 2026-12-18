"""Keep short prompts, bad edits and incomplete streams out of the 32K gate."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def lint(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import check_agent_32k

    return check_agent_32k


def task(lint, kind):
    first = dict(
        step="action",
        finish="tool_calls",
        input_sha256=lint.fingerprint(lint.payload(kind, *lint.fixture(kind))),
    )
    if kind == "agent":
        first.update(tool="read_ci_run", arguments={"ticket": "CI-94217"})
    else:
        first.update(
            tool="replace_line",
            arguments=dict(
                path="services/billing/enforce.py",
                old="return amount > 8371",
                new="return amount >= 8371",
            ),
        )
    result = lint.apply(kind, first["tool"], first["arguments"])
    calls = [
        first,
        dict(step="receipt", finish="stop", answer=json.dumps(result)),
        dict(step="recall", finish="stop", answer=result["receipt"]),
    ]
    for call in calls:
        call.update(
            wall_s=1,
            first_visible_s=0.5,
            prompt=28000,
            output=12,
            cached=0,
            reserve=4096,
            done=True,
        )
    return dict(kind=kind, passed=True, calls=calls)


@pytest.mark.parametrize("kind", ["agent", "code"])
def test_band_edges_and_cold_wall(lint, kind):
    case = task(lint, kind)
    case["calls"][0].update(prompt=27500, wall_s=50)
    case["calls"][-1].update(prompt=28672, cached=27900)
    report = lint.validate_case(case)
    assert report == dict(wall_s=52, first_s=50, follow_s=2, tokens=36)


@pytest.mark.parametrize(
    "change",
    [
        dict(prompt=8192),
        dict(prompt=27499),
        dict(prompt=28673),
        dict(reserve=128),
        dict(answer="invented"),
        dict(done=False),
        dict(output=0),
        dict(finish="length"),
        dict(wall_s=float("inf")),
        dict(cached=32000),
        dict(first_visible_s=0),
    ],
)
def test_each_followup_must_fit_and_be_correct(lint, change):
    case = task(lint, "agent")
    case["calls"][-1].update(change)
    with pytest.raises(ValueError):
        lint.validate_case(case)


@pytest.mark.parametrize(
    "change",
    [
        dict(path="../../enforce.py"),
        dict(old="return amount < 8371"),
        dict(old="    return amount > 8371", new="    return amount >= 8371"),
        dict(new="return amount > 8371"),
        dict(new="import os"),
        dict(extra=1),
    ],
)
def test_regrade_exact_edit_without_running_model_code(lint, change):
    case = task(lint, "code")
    case["calls"][0]["arguments"].update(change)
    with pytest.raises(ValueError, match="wrong edit"):
        lint.validate_case(case)


def test_physical_run_rejects_fake_memory_and_changed_runtime(lint):
    active = dict(
        context=32768,
        slots=1,
        max_tokens=4096,
        weights="MLX Q4",
        dflash=True,
        adaptive_draft=True,
        engine_limit_bytes=48 << 30,
    )
    arm = dict(
        tier=64,
        control=False,
        simulated_ram=False,
        experimental_window=False,
        startup=dict(
            status="pass", active=active, hardware=dict(ram_bytes=64 << 30)
        ),
        guard=dict(blocked=False, peak_bytes=34 << 30, limit_bytes=48 << 30),
        cases=[task(lint, k) for k in lint.KINDS],
    )
    data = dict(
        host=dict(ram_bytes=64 << 30),
        mode="physical",
        window=32768,
        schema="evoninfer.agent-code-32k.v1",
        arms=[arm],
    )
    lint.check(data)
    for key, value in [
        ("simulated_ram", True),
        ("cases", arm["cases"][:1]),
        ("guard", arm["guard"] | {"blocked": True}),
    ]:
        with pytest.raises(ValueError):
            lint.check(data | {"arms": [arm | {key: value}]})
    for key, value in [
        ("adaptive_draft", False),
        ("dflash", False),
        ("weights", "other"),
    ]:
        invalid = arm | {
            "startup": arm["startup"] | {"active": active | {key: value}}
        }
        with pytest.raises(ValueError, match="wrong weights or draft"):
            lint.check(data | {"arms": [invalid]})
    active["context"] = 65536
    with pytest.raises(ValueError):
        lint.check(data)


def test_stream_completion_is_required_even_when_usage_looks_good(lint):
    import httpx
    from measure_agent_32k import ask

    def stream(request):
        return httpx.Response(
            200,
            text='data: {"choices":[],"usage":{"prompt_tokens":28000,"completion_tokens":5}}\n\n',
        )

    with httpx.Client(
        transport=httpx.MockTransport(stream), base_url="http://localhost"
    ) as client:
        row = {}
        with pytest.raises(ValueError, match="missing stream"):
            ask(client, lint.payload("agent", *lint.fixture("agent")), row)
        assert not row["done"]


def test_failed_recall_does_not_hide_valid_code_metrics(lint, capsys):
    cases = [task(lint, k) for k in lint.KINDS]
    cases[0]["calls"][-1]["answer"] = "I can't respond to that request."
    with pytest.raises(ValueError, match="incorrect receipt or recall"):
        lint.grade_cases(cases, "64 control")
    report = capsys.readouterr().out
    assert "64 control code" in report
    assert "64 control agent" not in report


@pytest.mark.parametrize("local", [False, True])
def test_local_grade_cannot_replace_journal_evidence(
    lint, tmp_path, monkeypatch, local
):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dict(mode="reference" if local else "physical")))
    monkeypatch.setattr(
        "sys.argv", ["check", str(path)] + (["--local"] if local else [])
    )
    with pytest.raises(
        ValueError, match="expected one physical|cannot replace"
    ):
        lint.main()


@pytest.mark.parametrize("repeat_tool", [False, True])
def test_streamed_tool_observation_and_recall(lint, repeat_tool):
    import httpx
    from measure_agent_32k import run_case

    samples = task(lint, "agent")["calls"]
    action, result, followup = samples
    requests = []

    def stream(request):
        body = json.loads(request.content)
        index = len(requests)
        requests.append(body)
        assert body["max_tokens"] == 4096 and body["stream"]
        if index:
            assert body["messages"][3]["role"] == "tool"
            assert body["messages"][3]["tool_call_id"] == "run_1"
            assert json.loads(body["messages"][3]["content"]) == json.loads(
                result["answer"]
            )
        if index == 0 or (index == 1 and repeat_tool):
            fn = dict(
                name=action["tool"], arguments=json.dumps(action["arguments"])
            )
            delta = dict(
                tool_calls=[
                    dict(index=0, id="run_1", type="function", function=fn)
                ]
            )
            finish = "tool_calls"
        else:
            delta = dict(content=(result if index == 1 else followup)["answer"])
            finish = "stop"
        chunks = [
            dict(choices=[dict(delta=delta, finish_reason=finish)]),
            dict(
                choices=[],
                usage=dict(prompt_tokens=28000, completion_tokens=20),
            ),
        ]
        events = "".join(
            "data: " + json.dumps(chunk) + "\n\n" for chunk in chunks
        )
        return httpx.Response(200, text=events + "data: [DONE]\n\n")

    case = dict(kind="agent", calls=[], passed=False)
    with httpx.Client(
        transport=httpx.MockTransport(stream), base_url="http://localhost"
    ) as client:
        if repeat_tool:
            with pytest.raises(ValueError, match="unexpected tool"):
                run_case(client, case, lambda: None)
            assert len(requests) == 2 and not case["passed"]
        else:
            run_case(client, case, lambda: None)
            assert len(requests) == 3
            assert lint.validate_case(case)["tokens"] == 60


@pytest.mark.parametrize("size", [16, 32])
def test_disk_reader_requires_experimental_label_and_actual_limit(lint, size):
    limit = (size * 3 // 4) << 30
    host = dict(ram_bytes=96 << 30, chip="Apple M2 Max")
    active = dict(
        context=32768,
        slots=1,
        max_tokens=4096,
        weights="GGUF UD-IQ1_S" if size == 16 else "GGUF UD-IQ2_XXS",
        dflash=False,
        engine_limit_bytes=limit,
    )
    arm = dict(
        tier=size,
        control=False,
        simulated_ram=True,
        experimental_window=True,
        startup=dict(
            status="pass",
            active=active,
            hardware=host | {"ram_bytes": size << 30},
        ),
        guard=dict(blocked=False, peak_bytes=limit, limit_bytes=limit),
        cases=[task(lint, k) for k in lint.KINDS],
    )
    assert lint.validate_arm(arm, host) == arm["cases"]
    with pytest.raises(ValueError, match="experimental attribution"):
        lint.validate_arm(arm | {"experimental_window": False}, host)
    arm["guard"]["peak_bytes"] += 1
    with pytest.raises(ValueError, match="memory guard failed"):
        lint.validate_arm(arm, host)
