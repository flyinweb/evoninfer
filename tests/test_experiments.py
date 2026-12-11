"""Regression checks for the standalone evaluation tools."""

import json
import sys
import urllib.request
from pathlib import Path

import pytest

from evoninfer import benchmark
from evoninfer.client import Client


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    yield
    for name in ("bfcl_holdout", "recurrent_agent"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize(
    "native,gpu,penalty,gpu_tracks",
    [
        (2.5, 2.4, True, True),
        (2.5, 2.05, True, False),
        (2.26, 2.24, False, False),
    ],
)
def test_prefix_replay_compares_the_first_request_to_its_own_resident_median(
    scripts, native, gpu, penalty, gpu_tracks
):
    from measure_m2_prefix_replay import comparison

    requests = [
        dict(
            prefill_seconds=n,
            prefill_gpu_seconds=g,
            pageins=0,
            disk_read_bytes=0,
        )
        for n, g in [(native, gpu), (1.93, 1.90), (2.0, 2.0), (9.0, 8.0)]
    ]
    result = comparison(requests)
    assert result["prefill_seconds"]["resident_median"] == 2.0
    assert result["first_penalty"] is penalty
    assert result["gpu_tracks_penalty"] is gpu_tracks


@pytest.mark.parametrize(
    "launch,reset,extra,qualifies",
    [
        (9.0, 2.2, 1 << 30, True),
        (9.01, 1.0, 0, False),
        (7.0, 2.21, 0, False),
        (7.0, 1.0, (1 << 30) + 1, False),
    ],
)
def test_advice_pairs_charge_startup_and_enforce_resident_and_memory_limits(
    scripts, launch, reset, extra, qualifies
):
    from measure_m2_prefix_replay import advice_pairs

    def worker(index, hint, wall, resident_time, peak):
        return dict(
            worker=index,
            weight_advice=hint,
            launch_to_first_reply_s=wall,
            requests=[
                {},
                dict(prefill_seconds=resident_time, worker_peak_bytes=peak),
            ],
        )

    control = worker(2, False, 10.0, 2.0, 20 << 30)
    hinted = worker(1, True, launch, reset, (20 << 30) + extra)
    for pair in ([hinted, control], [control, hinted]):
        (result,) = advice_pairs(pair)
        assert result["control_worker"] == 2
        assert result["qualifies"] is qualifies


def test_verification_policy_is_local_to_its_requested_turn(scripts):
    from recurrent_agent import VerificationPolicy

    policy = VerificationPolicy(width=24, warmup=2, first_tool_cap=4)

    def options(roles):
        req = urllib.request.Request(
            "http://localhost/",
            data=json.dumps(
                {"messages": [{"role": role} for role in roles]}
            ).encode(),
        )
        return json.loads(policy.http_request(req).data).get(
            "nanoattention_options"
        )

    assert options(["user"]) is None
    assert options(["user", "assistant", "tool"]) == {"verify_cap": 4}
    assert options(["user", "tool", "user"]) is None
    assert options(["user", "tool", "user", "tool"]) is None
    assert options(["user", "tool", "user", "tool", "user"]) == {
        "hint_width": 24
    }


@pytest.mark.parametrize("capped", [False, True])
def test_recurrent_failure_keeps_both_turns_of_a_missing_tool_call(
    scripts, monkeypatch, capped
):
    from recurrent_agent import measure

    def turn(client, messages, tools, cap):
        selection = not client.requests
        tokens = 12 if selection else 512 if capped else 8
        client.requests.append({"usage": {"completion_tokens": tokens}})
        if capped and not selection:
            raise ValueError(f"Output limit reached ({cap} tokens)")
        return {
            "role": "assistant",
            "content": "Receipt: EV-0000000000" if selection else "Unknown.",
            "reasoning_content": "private fixture field",
        }

    monkeypatch.setattr(Client, "turn", turn)
    run = measure(
        "http://localhost/v1",
        2610,
        1,
        "low",
        capture=True,
        api_key="synthetic-fixture-key",
    )
    (case,) = run["cases"]
    assert not case["passed"] and case["selected_calls"] == []
    assert case["selection_receipts"] == ["EV-0000000000"]
    assert case["expected_receipt"] != case["selection_receipts"][0]
    assert case["turn_tokens"] == [12, 512 if capped else 8]
    assert case["output_tokens"] == sum(case["turn_tokens"])
    assert "private fixture field" not in json.dumps(case)
    assert [t["phase"] for t in case["turns"]] == [
        "tool_selection",
        "final_answer",
    ]
    assert [t["completion_tokens"] for t in case["turns"]] == case[
        "turn_tokens"
    ]
    assert (case["turns"][1]["response_sha256"] is None) == capped
    from site_peak import check_turns

    check_turns(case)
    if capped:
        assert case["failed_phase"] == "final_answer"
        assert "observed_answer" not in case
    else:
        assert case["observed_answer"] == "Unknown."


def test_recurrent_message_fingerprints_preserve_call_binding_and_semantic_changes(
    scripts,
):
    from recurrent_agent import attach_turns

    def hashed(identifier, content):
        history = [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": identifier,
                        "function": {"name": "read_ci_run", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": identifier, "content": content},
        ]
        grade = {}
        attach_turns(
            history,
            [
                (
                    grade,
                    "final_answer",
                    2,
                    {"role": "assistant", "content": "done"},
                    {"usage": {"completion_tokens": 1}},
                )
            ],
        )
        return grade["turns"][0]

    assert hashed("call-a", "passed") == hashed("call-b", "passed")
    assert (
        hashed("call-a", "passed")["history_sha256"]
        != hashed("call-a", "failed")["history_sha256"]
    )


@pytest.mark.parametrize("emission_batch_count", [1, 2])
def test_width_probe_keeps_independent_emissions_that_disagree_with_scoring(
    scripts, tmp_path, emission_batch_count
):
    from probe_recurrent_width import replay

    window = list(range(8))

    class Session:
        def request(self, req):
            emitting = req["max_tokens"] == 9
            return dict(
                tokens=window + ([1] if emitting else []),
                cache_before=10,
                prefill_tokens=1,
                prefill_logits=[1.0, 1.5],
                final_logits=[2.0, 1.5],
                speculative_batches=emission_batch_count if emitting else 1,
                speculative_proposed=7,
                speculative_accepted=7,
                hint_rounds=1,
                hint_accepted=7,
            )

    arm = replay(Session(), tmp_path / "test.kv", [2] * 11, window, 8)
    assert arm["observed_next"] == 1 and arm["final_row"]["top_id"] == 0
    assert arm["comparable"] == (emission_batch_count == 1)
    assert not arm["eligible"]


def test_fixed_width_mode_study_freezes_both_requests_and_balances_workers(
    scripts, tmp_path
):
    from collections import Counter
    from types import SimpleNamespace

    from probe_recurrent_width import replay, schedule

    orders = schedule(SimpleNamespace(compare_moe=True))
    assert len(orders) == 2
    assert orders[1] == orders[0][::-1]
    assert Counter(orders[0]) == {(8, 0): 12, (8, 1): 12, (8, 2): 12}
    sent = []
    window = list(range(8))
    logits = [0.0] * 1302
    logits[279], logits[1301] = 1.0, 1.25

    class Session:
        def request(self, req):
            sent.append(req)
            return dict(
                tokens=window + ([279] if req["max_tokens"] == 9 else []),
                cache_before=10,
                prefill_tokens=1,
                prefill_logits=logits,
                final_logits=logits,
                dispatches=117,
                speculative_batches=1,
                speculative_proposed=7,
                speculative_accepted=7,
                hint_rounds=1,
                hint_accepted=7,
            )

    arm = replay(Session(), tmp_path / "frozen", [2] * 11, window, 8, 2)
    assert [r["moe_mode"] for r in sent] == [2, 2]
    assert all(r["verify_cap"] == 8 and r["hint_ids"] == window for r in sent)
    assert (
        arm["comparable"]
        and arm["observed_next"] == 279
        and not arm["eligible"]
    )
    assert arm["moe_mode"] == 2 and arm["margin_279_over_1301"] == -0.25
    assert arm["scored_dispatches"] == arm["emitted_dispatches"] == 117


@pytest.mark.parametrize("mode", [None, 0, 1, 2])
def test_expert_mode_is_sent_on_both_turns(scripts, mode):
    from recurrent_agent import VerificationPolicy

    body = []

    class Capture(urllib.request.BaseHandler):
        def default_open(self, request):
            body.append(json.loads(request.data))
            raise InterruptedError("Captured before network access")

    client = Client("http://localhost/v1", "test", "ticket", moe_mode=mode)
    client.http.add_handler(VerificationPolicy(0, 1, 4))
    client.http.add_handler(Capture())
    for roles in (["user"], ["user", "assistant", "tool"]):
        with pytest.raises(InterruptedError, match="Captured"):
            client.turn([{"role": role} for role in roles])
    options = {} if mode is None else {"moe_mode": mode}
    assert body[0].get("nanoattention_options", {}) == options
    assert body[1]["nanoattention_options"] == {**options, "verify_cap": 4}


def test_matched_expert_modes_use_separate_cache_scopes(monkeypatch):
    def job(
        url,
        key,
        seed,
        index,
        lines,
        scope,
        mode,
        external_model,
        reference_effort,
    ):
        assert external_model is None and not reference_effort
        return dict(scope=scope, mode=mode, passed=True, wall_s=1, requests=[])

    monkeypatch.setattr(benchmark, "_job", job)
    scopes = []
    for mode in (0, 1):
        result = benchmark.measure("", "", 7, 4, 2, 0, moe_mode=mode)
        (scope,) = {case["scope"] for case in result["cases"]}
        assert {case["mode"] for case in result["cases"]} == {mode}
        scopes.append(scope)
    assert scopes[0] != scopes[1]


def test_bfcl_keeps_literal_values_and_rejects_unknown_arguments(scripts):
    from bfcl_holdout import expressions_for, schema

    batch = [
        ("a", "lookup", {"name": "O'Reilly"}),
        ("b", "lookup", {"other": "value"}),
        ("c", "undeclared", {}),
    ]
    expressions, positions, observations = expressions_for(
        batch, {"lookup": {"name"}}
    )
    assert expressions == ['lookup(name="O\'Reilly")']
    assert positions == [0]
    assert len(observations) == len(batch)
    assert schema(
        {"type": "list", "items": {"type": "bool"}},
        {"list": "array", "bool": "boolean"},
    ) == {"type": "array", "items": {"type": "boolean"}}


@pytest.mark.parametrize(
    ("key", "reference_effort"),
    [("", None), ("peer-only-key", None), ("", "off"), ("", "none")],
)
def test_portable_endpoint_grades_same_tickets_without_native_credentials(
    key, reference_effort, tmp_path, monkeypatch
):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    observed = []
    monkeypatch.setenv("EVONINFER_API_KEY", "unused-owner-secret")
    monkeypatch.setenv("EVON_BENCH_API_KEY", key)

    class Peer(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            observed.append((body, dict(self.headers)))
            messages = body["messages"]
            if messages[-1]["role"] == "tool":
                answer = {
                    "role": "assistant",
                    "content": messages[-1]["content"],
                }
            else:
                ticket = messages[-1]["content"].split()[3].rstrip(".")
                answer = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "lookup_1",
                            "type": "function",
                            "function": {
                                "name": "read_ci_run",
                                "arguments": json.dumps({"ticket": ticket}),
                            },
                        }
                    ],
                }
            reply = json.dumps(
                {"choices": [{"message": answer, "finish_reason": "stop"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Peer) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            dest = tmp_path / "trial.json"
            benchmark.main(
                [
                    "--url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                    *(
                        ["--match-reference", reference_effort]
                        if reference_effort
                        else []
                    ),
                    "--openai-model",
                    "peer-qwen",
                    "--jobs",
                    "1",
                    "--clients",
                    "1",
                    "--reference-lines",
                    "160",
                    "--output",
                    str(dest),
                ]
            )
        finally:
            server.shutdown()
            thread.join()
    assert len(observed) == 2
    for body, headers in observed:
        if reference_effort:
            assert body["max_completion_tokens"] == 256
            assert body["reasoning_effort"] == reference_effort
            assert body["user"] == "bench-1208"
        else:
            assert set(body) == {
                "model",
                "temperature",
                "max_tokens",
                "messages",
                "tools",
            }
            assert body["max_tokens"] == 256
        assert body["model"] == "peer-qwen"
        assert headers.get("Authorization") == (
            "Bearer " + key if key else None
        )
        assert not any(name.lower().startswith("x-nano") for name in headers)
    result = json.loads(dest.read_text())
    assert result["passed"] == 1
    assert result["output_tokens"] is result["decode_tps"] is None
    assert result["end_to_end_tps"] is None
    reference = (
        Path(__file__).parents[1] / "docs/evidence/qualified-agents.json"
    )
    assert (
        result["cases"][0]["input_sha256"]
        == json.loads(reference.read_text())["trials"][0]["stock"]["cases"][0][
            "input_sha256"
        ]
    )
    assert "unused-owner-secret" not in dest.read_text()
    assert "peer-only-key" not in dest.read_text()


def test_pooled_agent_trials_keep_failures_and_refuse_mismatched_inputs(
    scripts,
):
    from copy import deepcopy

    from score_agent_trials import pool_trials

    pinned = json.loads(
        (
            Path(__file__).parents[1] / "docs/evidence/qualified-agents.json"
        ).read_text()
    )
    stock = [deepcopy(row["stock"]) for row in pinned["trials"]]
    report = pool_trials(stock, pinned)
    assert report["passed"] == 25 and report["requested"] == 32
    assert report["correct_per_minute"] == pytest.approx(3.4985554768)
    assert (
        report["p95_job_s"]
        == sorted(c["wall_s"] for r in stock for c in r["cases"])[30]
    )
    with pytest.raises(ValueError, match="seed"):
        pool_trials([*stock[:-1], stock[0]], pinned)
    stock[0]["cases"][0]["input_sha256"] = "different-input"
    with pytest.raises(ValueError, match="fingerprints"):
        pool_trials(stock, pinned)


def test_download_experiment_omits_the_bytes_it_will_measure(
    scripts, tmp_path, monkeypatch
):
    import measure_model_resume as bench

    from evoninfer import model_transfer

    monkeypatch.setattr(model_transfer, "SPAN", 8)
    source = tmp_path / "original"
    source.write_bytes(bytes(range(1, 26)))
    staged = tmp_path / "partial"
    entry = {"size": 25, "digest": "example"}
    gaps = bench.stage_partial(staged, source, entry, (0, 2), 3)
    assert gaps == [[5, 8], [21, 24]]
    assert model_transfer.saved_bytes(staged, entry) == 19
    actual = (tmp_path / "partial.ranges").read_bytes()
    expected = bytearray(source.read_bytes())
    for a, b in gaps:
        expected[a:b] = b"\x00" * (b - a)
    assert actual == expected
