"""Regression checks for typed tool parameters and the bounded format retry."""

import json
import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evoninfer.engine import backend as service
from evoninfer.engine import proposals
from evoninfer.engine import protocol as schema_protocol
from evoninfer.engine.admission import FusedGate
from evoninfer.engine.sessions import AdmissionGate, ConversationPool, SlotView


def completion(message, tokens, reason="stop"):
    native = dict(
        new_prefill_tokens=11,
        prefill_seconds=0.5,
        decode_seconds=1,
        speculative_batches=4,
        speculative_accepted=8,
        speculative_proposed=12,
        cache_after=100,
        kv_valid_bytes=96,
    )
    return dict(
        choices=[dict(message=message, finish_reason=reason)],
        usage=dict(
            completion_tokens=tokens, prompt_tokens=32, total_tokens=32 + tokens
        ),
        nanoattention=native,
    )


@pytest.mark.parametrize("draft, resident", [(False, 1), (True, 4)])
def test_native_profile_uses_only_supported_slot_and_prefix_operations(
    tmp_path, monkeypatch, draft, resident
):
    from evoninfer import config
    from evoninfer.engine import admission, load

    binary = tmp_path / "native/bin/nano"
    binary.parent.mkdir(parents=True)
    binary.touch()
    (tmp_path / "config.json").write_text('{"vocab_size": 256}')
    (tmp_path / "chat_template.jinja").touch()
    monkeypatch.setattr(config, "build_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "native_library", lambda: binary)
    monkeypatch.setattr(config, "model_path", lambda role: tmp_path)
    monkeypatch.setattr(admission, "FusedGate", Mock())
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2, 3]
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **kw: tokenizer
            )
        ),
    )
    with patch.dict(os.environ):
        pool = load.create(8192, 4096, "low", 4, use_draft=draft)
        assert len(pool.slots) == resident and pool.prefix_cache is draft
        assert os.environ["NANO_SESSION_SLOTS"] == str(resident)
        slot = pool.slots[0]
        assert slot.use_draft is draft
        request = {
            "model": config.MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8,
            "nanoattention_options": {"verify_cap": 1},
        }
        if draft:
            assert slot.prepare(request)["decode_options"] == {"verify_cap": 1}
        else:
            with pytest.raises(
                service.qwen4_adapter.AdapterError, match="require DFlash2"
            ):
                slot.prepare(request)


class ServiceChecks(unittest.TestCase):
    def test_fused_parser_preserves_prose_and_typed_boolean_tool_calls(self):
        protocol = service.protocol
        tools = [
            dict(
                type="function",
                function=dict(
                    name="list_items",
                    parameters=dict(
                        type="object",
                        properties={
                            "hidden": {"type": "boolean"},
                            "label": {"type": "string"},
                        },
                        required=["hidden", "label"],
                    ),
                ),
            )
        ]
        content = "Let me look.<tool_call>\n<function=list_items>\n<parameter=hidden>\nTrue\n</parameter>\n<parameter=label>\nFalse\n</parameter>\n</function>\n</tool_call>"
        with patch.object(protocol, "_coerce", protocol._coerce):
            schema_protocol.configure_tool_parser(normalize_schema=False)
            parsed = protocol.parse_completion(
                content, tools, stopped=True, thinking_prefilled=False
            )
            self.assertEqual(parsed["content"], "Let me look.")
            self.assertEqual(parsed["finish_reason"], "tool_calls")
            (call,) = parsed["tool_calls"]
            self.assertEqual(
                json.loads(call["function"]["arguments"]),
                {"hidden": True, "label": "False"},
            )

    def test_first_tool_verification_keeps_explicit_options_and_groups_parallel_results(
        self,
    ):
        backend = object.__new__(service.LocalBackend)
        backend.use_draft = True
        first = [
            {"role": "user"},
            {"role": "assistant"},
            {"role": "tool"},
            {"role": "tool"},
        ]
        base = service.qwen4_adapter.Qwen4Backend
        cases = [
            (first, {}, {"verify_cap": 1}),
            (first, {"verify_cap": 4}, {"verify_cap": 4}),
            (first, {"lookup_width": 4}, {"lookup_width": 4}),
            (first, {"hint_width": 32}, {"hint_width": 32, "verify_cap": 1}),
            (
                first,
                {"hint_width": 32, "verify_cap": 4},
                {"hint_width": 32, "verify_cap": 4},
            ),
            (
                first + [{"role": "assistant"}, {"role": "tool"}],
                {},
                {"hint_width": 32},
            ),
            (
                first + [{"role": "assistant"}, {"role": "tool"}],
                {"hint_width": 32},
                {"hint_width": 32},
            ),
        ]
        with (
            patch.dict(
                os.environ,
                NANO_FUSED_RUNTIME="1",
                NANO_DFLASH_FIRST_TOOL_EXACT="1",
                NANO_TOOL_REASONING="inherit",
            ),
            patch.object(base, "prepare", return_value={}) as prepare,
        ):
            for messages, options, expected in cases:
                with self.subTest(options=options, messages=messages):
                    backend.prepare(
                        dict(
                            tools=[{}],
                            messages=messages,
                            nanoattention_options=options,
                        )
                    )
                    self.assertEqual(
                        prepare.call_args.args[0]["nanoattention_options"],
                        expected,
                    )

    def test_edited_reply_requires_matching_user_goal_and_tool_step(self):
        def batch(name, ident):
            return {
                "role": "assistant",
                "tool_calls": [{"id": ident, "function": {"name": name}}],
            }

        def returned(ident, content):
            return {"role": "tool", "tool_call_id": ident, "content": content}

        user1 = {
            "role": "user",
            "content": "Look up shipment BX13 and return its current status and receipt.",
        }
        user2 = {
            "role": "user",
            "content": "Look up shipment BX27 and return its current status and receipt.",
        }
        obs1 = returned("a", '{"receipt":"R142","id":"BX13","status":"ready"}')
        obs2 = returned("b", '{"receipt":"R407","id":"BX27","status":"ready"}')
        confirmed = "Shipment BX13 is ready, receipt R142."
        past = [
            user1,
            batch("track", "a"),
            obs1,
            {"role": "assistant", "content": confirmed},
        ]

        def propose(extra):
            return proposals.edit_proposal(
                {
                    "reordered_messages": past + extra,
                    "verified_raw": {3: confirmed},
                }
            )

        self.assertEqual(
            propose([user2, batch("track", "b"), obs2]),
            "Shipment BX27 is ready, receipt R407.",
        )
        self.assertEqual(
            propose(
                [
                    {"role": "user", "content": "Cancel my delivery now."},
                    batch("track", "b"),
                    obs2,
                ]
            ),
            "",
        )
        self.assertEqual(propose([user2, batch("cancel", "b"), obs2]), "")
        self.assertEqual(propose([batch("track", "b"), obs2]), "")
        self.assertEqual(
            propose(
                [
                    user2,
                    batch("look_up", "x"),
                    returned("x", "BX27"),
                    batch("track", "b"),
                    obs2,
                ]
            ),
            "",
        )
        tool_plan = dict(
            reordered_messages=past + [user2, batch("track", "b"), obs2],
            thinking_prefilled=True,
            verified_raw={
                3: "Earlier internal reasoning</think>Shipment BX13 is ready."
            },
        )
        self.assertEqual(
            proposals.edit_proposal(tool_plan),
            "</think>Shipment BX27 is ready.",
        )
        self.assertEqual(
            proposals.edit_proposal(tool_plan, allow_structured_history=True),
            "Earlier internal reasoning</think>Shipment BX27 is ready.",
        )
        changed_shape = dict(
            tool_plan,
            reordered_messages=[
                *tool_plan["reordered_messages"][:-1],
                returned("b", '{"new":"value"}'),
            ],
        )
        self.assertFalse(
            proposals.edit_proposal(
                changed_shape, allow_structured_history=True
            ).startswith("Earlier")
        )
        tool_plan["reordered_messages"][3] = batch("track", "followup")
        self.assertEqual(proposals.edit_proposal(tool_plan), "")
        self.assertEqual(
            proposals.edit_proposal(tool_plan, allow_structured_history=True),
            "",
        )

    def test_inferd_queue_holds_permits_until_fifo_requests_complete(self):
        gate = FusedGate(1)
        self.assertTrue(gate.acquire())
        admitted = threading.Event()
        completed = threading.Event()

        def waiting_client():
            self.assertTrue(gate.acquire())
            admitted.set()
            gate.release()
            completed.set()

        worker = threading.Thread(target=waiting_client)
        worker.start()
        try:
            with gate.condition:
                # Condition.wait_for sleeps on notifications. The Rust counter is live
                # while the ticket waits, so wait in short bounded intervals instead.
                import time

                limit = time.monotonic() + 2
                while gate.issued != 2 and time.monotonic() < limit:
                    gate.condition.wait(0.01)
                self.assertEqual(gate.issued, 2)
            self.assertFalse(gate.acquire())
            self.assertFalse(admitted.is_set())
        finally:
            gate.release()
            worker.join(3)
        self.assertTrue(completed.is_set())
        self.assertTrue(gate.acquire())
        gate.release()

    def test_tool_results_get_two_turns_before_an_ordinary_waiter(self):
        import time

        gate = FusedGate(4)
        self.assertTrue(gate.acquire())
        order = []
        threads = []

        def work(label, role):
            if gate.acquire_for({"messages": [{"role": role}]}):
                order.append(label)
                gate.release()

        try:
            for label, role in enumerate(("user", "tool", "tool", "tool")):
                thread = threading.Thread(target=work, args=(label, role))
                threads.append(thread)
                thread.start()
                deadline = time.monotonic() + 3
                while (
                    gate.outstanding() != label + 2
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.002)
                self.assertEqual(gate.outstanding(), label + 2)
        finally:
            gate.release()
            for thread in threads:
                thread.join(3)
        self.assertEqual(order, [1, 2, 0, 3])
        self.assertEqual(gate.statistics()["admission_peak"], 5)

    def test_parked_tool_rendering_is_scoped_and_restores_without_gpu_reuse(
        self,
    ):
        def slot(**kwargs):
            backend = Mock(context=512, records=[], cached_ids=[])
            backend.prepare.side_effect = lambda data: {
                "reset": True,
                "ids": [1],
            }
            return backend

        pool = ConversationPool(slot, 1, fused=True)
        prompt = [{"role": "user", "content": "check"}]
        pool.prepare(dict(user="a", messages=prompt))
        pool.slots[0].records.append({"raw": "a-only"})
        pool.awaiting_tools.add(0)
        pool.prepare(dict(user="b", messages=prompt))
        self.assertEqual(pool.slots[0].records, [])
        pool.prepare(dict(user="a", messages=prompt))
        self.assertEqual(pool.slots[0].records, [{"raw": "a-only"}])
        self.assertTrue(pool.slots[0].needs_reset)
        self.assertEqual(pool.slots[0].cached_ids, [])

    def test_native_headroom_forces_eviction_and_preserves_other_slot(self):
        def slot(**options):
            item = Mock(context=512, records=[], needs_reset=False)
            item.prepare.side_effect = lambda payload: payload
            return item

        pool = ConversationPool(slot, 4, fused=True)

        def request(label):
            return {"messages": [{"role": "user", "content": label}]}

        self.assertEqual(pool.prepare(request("a"))[0], 0)
        memory = dict(
            resident_slots=1,
            metal_allocated_bytes=32 << 30,
            metal_recommended_bytes=78 << 30,
            shared_arena_bytes=3 << 30,
            kv_allocated_bytes=3 << 30,
            can_grow_slots=True,
            resident_permits=0,
        )
        pool.observe_native(memory)
        self.assertEqual(pool.prepare(request("b"))[0], 1)
        pool.observe_native(
            dict(
                memory,
                resident_slots=2,
                can_grow_slots=False,
                resident_permits=1,
            )
        )
        self.assertEqual(pool.prepare(request("c"))[0], 0)
        self.assertEqual(pool.prepare(request("b"))[0], 1)
        self.assertEqual(len(pool.owners), 2)
        self.assertTrue(pool.slots[0].needs_reset)

    def test_serial_completed_tasks_reuse_one_native_slot_until_a_tool_is_pending(
        self,
    ):
        def slot(**options):
            item = Mock(context=512, records=[], needs_reset=False)
            item.prepare.side_effect = lambda body: body
            return item

        pool = ConversationPool(slot, 4, fused=True)

        def request(label):
            return {"messages": [{"role": "user", "content": label}]}

        self.assertEqual(pool.prepare(request("first"))[0], 0)
        pool.observe_native(
            dict(
                resident_slots=1,
                metal_allocated_bytes=32 << 30,
                metal_recommended_bytes=78 << 30,
                shared_arena_bytes=3 << 30,
                kv_allocated_bytes=3 << 30,
                can_grow_slots=True,
                resident_permits=0,
                inferd_core_linked=True,
            )
        )
        self.assertEqual(pool.prepare(request("serial next"))[0], 0)
        pool.awaiting_tools.add(0)
        self.assertEqual(pool.prepare(request("other tool agent"))[0], 1)

    def test_one_native_process_routes_both_slots_and_invalidates_them_on_failure(
        self,
    ):
        def backend(**options):
            return Mock(
                context=128,
                epoch=1,
                records=["previous"],
                needs_reset=False,
                worker=object(),
            )

        transport = Mock()
        launch = Mock()
        launch.__enter__ = Mock(return_value=transport)
        start = Mock(return_value=launch)
        pool = ConversationPool(backend, 2, native_factory=start)
        a = SlotView(pool, 0, ["nano"], 30).__enter__()
        b = SlotView(pool, 1, ["nano"], 30).__enter__()
        a.request({"id": 12})
        b.request({"id": 20})
        self.assertEqual(start.call_count, 1)
        self.assertEqual(pool.worker_starts, 1)
        self.assertEqual(
            [c.args[0]["slot"] for c in transport.request.call_args_list],
            [0, 1],
        )
        a.close(graceful=False)
        transport.close.assert_called_once_with(graceful=False)
        for slot in pool.slots:
            self.assertIsNone(slot.worker)
            self.assertTrue(slot.needs_reset)
            self.assertEqual(slot.epoch, 2)
            self.assertEqual(slot.records, [])
        with self.assertRaises(RuntimeError):
            b.request({"id": 21})

    def test_two_admitted_requests_share_one_gpu(self):
        gate = AdmissionGate(2)
        gpu = gate.gpu
        self.assertTrue(gate.acquire())
        waiting = threading.Event()
        finished = threading.Event()

        def get_gpu():
            waiting.set()
            return gpu.acquire()

        gate.gpu = Mock(acquire=get_gpu, release=gpu.release)

        def second():
            self.assertTrue(gate.acquire())
            gate.release()
            finished.set()

        thread = threading.Thread(target=second)
        thread.start()
        try:
            self.assertTrue(waiting.wait(1))
            self.assertFalse(gate.acquire())
            self.assertFalse(finished.is_set())
        finally:
            gate.release()
            thread.join(2)
        self.assertTrue(finished.is_set())

    def test_pool_uses_exact_prefixes_and_evicts_least_recently_used_conversation(
        self,
    ):
        def slot():
            item = Mock(
                context=128,
                worker_starts=1,
                failures=0,
                active=False,
                records=["old turn"],
            )
            item.prepare.side_effect = lambda payload: payload
            return item

        pool = ConversationPool(slot, 2)

        def history(name, followup=False):
            msgs = [
                dict(role="system", content="runbook"),
                dict(role="user", content=name),
            ]
            if followup:
                msgs.extend(
                    [
                        dict(role="assistant", content="first result"),
                        dict(role="user", content="next"),
                    ]
                )
            return dict(messages=msgs)

        self.assertEqual(pool.prepare(history("a"))[0], 0)
        self.assertEqual(pool.prepare(history("b"))[0], 1)
        self.assertEqual(pool.prepare(history("a", True))[0], 0)
        self.assertEqual(pool.prepare(history("c"))[0], 1)
        self.assertEqual(pool.slots[1].records, [])
        self.assertTrue(pool.slots[1].needs_reset)
        self.assertEqual(pool.worker_starts, 2)
        pool.close()
        for s in pool.slots:
            s.close.assert_called_once()

    def test_cross_session_prefix_boundaries_and_user_scopes(self):
        marker = [41, 42]
        ids = [1] * 9000 + marker + [5] * 44

        def slot():
            item = Mock(context=16384, records=[], cached_ids=[])
            item.tokenizer.encode.return_value = marker
            item.prepare.side_effect = lambda p: {
                "reset": p.get("reset", True),
                "ids": ids,
            }
            return item

        pool = ConversationPool(slot, 2)
        pool.prefix_cache = True
        base = {
            "messages": [
                {"role": "system", "content": "guide"},
                {"role": "user", "content": "find"},
            ]
        }
        i, _ = pool.prepare(base)
        count, anon, boundary = pool.prefix_plan[i]
        self.assertEqual(boundary, 9000)
        self.assertEqual(count, 9000)
        i, _ = pool.prepare(dict(base, user="one"))
        count, first, boundary = pool.prefix_plan[i]
        self.assertEqual(boundary, 9000)
        self.assertEqual(count, len(ids) - 1)
        self.assertNotEqual(first, anon)
        i, _ = pool.prepare(dict(base, user="two"))
        self.assertNotEqual(pool.prefix_plan[i][1], first)
        i, _ = pool.prepare(dict(base, user="two", reset=False))
        self.assertEqual(pool.prefix_plan[i][0], 0)
        pool.semantic_checkpoints = True
        i, _ = pool.prepare(base)
        self.assertEqual(pool.prefix_plan[i], (9000, anon, 0))
        scoped = dict(
            base,
            tools=[{"type": "function"}],
            temperature=0,
            reasoning_effort="off",
            response_format={"type": "json_object"},
        )
        i, _ = pool.prepare(scoped)
        self.assertEqual(pool.prefix_plan[i], (9000, anon, 9000))
        for changes in (
            {"temperature": 1},
            {"reasoning_effort": "low"},
            {"tools": []},
            {"response_format": None},
        ):
            i, _ = pool.prepare(dict(scoped, **changes))
            self.assertEqual(pool.prefix_plan[i], (9000, anon, 0))

    def test_long_prefix_comparison_uses_whole_common_blocks_and_reserves_a_suffix(
        self,
    ):
        from evoninfer.benchmark import common_checkpoint

        left = [1, 2, 3, 4, 5, 6, 7]
        self.assertEqual(common_checkpoint(left, [1, 2, 0, 4, 5, 6, 7], 2), 2)
        self.assertEqual(common_checkpoint(left, left[:4], 2), 2)
        self.assertEqual(common_checkpoint(left, left, 2), 6)
        self.assertEqual(common_checkpoint([], left, 2), 0)

    def test_parameter_types(self):
        protocol = service.protocol
        with (
            patch.object(
                protocol, "parse_completion", protocol.parse_completion
            ),
            patch.object(protocol, "_coerce", protocol._coerce),
        ):
            schema_protocol.configure_tool_parser()
            props = {
                "flag": {"type": "boolean", "optional": True},
                "optional": {"type": "string"},
            }
            schema = {
                "type": "object",
                "properties": props,
                "required": ["flag"],
                "additionalProperties": False,
            }
            tools = [
                dict(
                    type="function",
                    function=dict(name="read_flag", parameters=schema),
                )
            ]

            def parse(parameters):
                body = (
                    "<tool_call>\n<function=read_flag>\n"
                    + parameters
                    + "\n</function>\n</tool_call>"
                )
                return protocol.parse_completion(
                    body, tools, thinking_prefilled=False
                )

            self.assertTrue(
                parse("<parameter=flag>True</parameter>")["tool_calls"]
            )
            self.assertFalse(
                parse("<parameter=flag>1</parameter>")["tool_calls"]
            )
            self.assertFalse(
                parse("<parameter=optional>x</parameter>")["tool_calls"]
            )
            self.assertFalse(
                parse(
                    "<parameter=flag>false</parameter><parameter=unknown>2</parameter>"
                )["tool_calls"]
            )
            self.assertEqual(
                protocol._coerce("True", {"type": "string"}), "True"
            )
            self.assertIn("optional", schema["properties"]["flag"])

    def test_interrupted_browser_read_cannot_repeat_a_submission(self):
        backend = object.__new__(service.LocalBackend)
        call = {"id": "c", "function": {"name": "browser_click"}}
        history = [
            dict(
                role="user", content="Submit once and report the confirmation."
            ),
            dict(role="assistant", tool_calls=[call]),
            dict(
                role="tool",
                tool_call_id="c",
                content="Page URL: http://localhost/result\nReceipt B",
            ),
        ]
        plan = dict(
            tools=[{"function": {"name": "browser_read"}}],
            budget=96,
            payload=dict(messages=history, max_completion_tokens=96),
        )
        raw = "\n<tool_call> <function=browser_read> </function>"
        stopped = completion(
            dict(content=raw, reasoning_content="Checking."), 24
        )
        base = service.qwen4_adapter.Qwen4Backend
        with (
            patch.object(
                base,
                "execute",
                side_effect=[stopped, completion(dict(content="Receipt B"), 5)],
            ),
            patch.object(base, "prepare", return_value={}) as prepare,
        ):
            response = backend.execute(plan)
        retry = prepare.call_args.args[0]
        self.assertEqual(retry["tools"], [])
        self.assertEqual(retry["tool_choice"], "none")
        self.assertEqual(retry["messages"][:-1], history)
        self.assertEqual(retry["max_tokens"], 72)
        self.assertEqual(retry["max_completion_tokens"], 72)
        self.assertEqual(response["usage"]["completion_tokens"], 29)
        reply = response["choices"][0]["message"]
        self.assertEqual(reply["content"], "\nReceipt B")
        self.assertEqual(reply["reasoning_content"], "Checking.")
        self.assertEqual(response["nanoattention"]["browser_answer_repair"], 1)
        for text in (
            raw.replace("read", "click"),
            "Example " + raw,
            raw + "</tool_call>",
        ):
            self.assertFalse(
                service.unfinished_browser_read(
                    plan["payload"],
                    completion(dict(content=text), 24)["choices"][0],
                )
            )
        choice = stopped["choices"][0]
        self.assertFalse(
            service.unfinished_browser_read(
                plan["payload"], dict(choice, finish_reason="length")
            )
        )
        with patch.object(base, "execute", return_value=stopped) as execute:
            with self.assertRaisesRegex(
                service.qwen4_adapter.AdapterError, "reply was incomplete"
            ):
                backend.execute(dict(plan, budget=30))
            self.assertEqual(execute.call_count, 1)
        history[-1]["tool_call_id"] = "different"
        self.assertFalse(
            service.unfinished_browser_read(plan["payload"], choice)
        )

    def test_retry_honors_budget_and_reports_both_native_attempts(self):
        backend = object.__new__(service.LocalBackend)
        schema = dict(
            type="function",
            function=dict(
                name="read", parameters={"type": "object", "properties": {}}
            ),
        )
        msg = dict(
            role="assistant",
            content="<tool_call><function=read><parameter=bad\n</parameter></function></tool_call>",
        )
        plan = dict(
            tools=[schema],
            budget=64,
            payload=dict(
                messages=[dict(role="user", content="Read.")],
                max_completion_tokens=64,
            ),
        )
        success = dict(
            role="assistant",
            content="",
            tool_calls=[{"function": {"name": "read", "arguments": "{}"}}],
        )
        base = service.qwen4_adapter.Qwen4Backend
        with (
            patch.dict(os.environ, NANO_RECOVER_TOOLS="1"),
            patch.object(
                base,
                "execute",
                side_effect=[
                    completion(msg, 24),
                    completion(success, 13, "tool_calls"),
                ],
            ),
            patch.object(base, "prepare", return_value={}) as prepare,
        ):
            result = backend.execute(plan)
        retried = prepare.call_args.args[0]
        self.assertEqual(retried["max_tokens"], 40)
        self.assertEqual(retried["max_completion_tokens"], 40)
        self.assertEqual(result["choices"][0]["message"], success)
        self.assertEqual(result["usage"]["completion_tokens"], 37)
        self.assertEqual(result["nanoattention"]["native_attempts"], 2)
        self.assertEqual(result["nanoattention"]["decode_seconds"], 2)
        self.assertEqual(len(plan["payload"]["messages"]), 1)

    def test_followup_keeps_system_prefix_and_explicit_effort(self):
        backend = object.__new__(service.LocalBackend)
        backend.use_draft = True
        backend.context = 128
        backend.tokenizer = Mock()
        backend.tokenizer.encode.return_value = [42]
        data = dict(messages=[dict(role="tool", content="3")], tools=[{}] * 8)

        def prep(payload):
            return dict(
                ids=[2, 3], suffix=[3], thinking_prefilled=True, budget=16
            )

        with (
            patch.dict(os.environ, NANO_TOOL_REASONING="tool-followup"),
            patch.object(
                service.qwen4_adapter.Qwen4Backend, "prepare", side_effect=prep
            ),
        ):
            self.assertEqual(backend.prepare(data)["ids"], [2, 3, 42])
            self.assertEqual(backend.prepare(data)["suffix"], [3, 42])
            self.assertEqual(
                backend.prepare(dict(data, reasoning_effort="high"))["ids"],
                [2, 3],
            )
            self.assertEqual(
                backend.prepare(
                    dict(data, messages=[dict(role="tool", content="Error")])
                )["ids"],
                [2, 3],
            )


if __name__ == "__main__":
    unittest.main()


def test_only_first_file_edits_lift_the_greedy_tool_cap(monkeypatch):
    backend = object.__new__(service.LocalBackend)
    backend.use_draft = True
    backend.command = ["nano", "--draft", "checkpoint"]
    messages = [
        {"role": "user", "content": "Rename the variable in the file"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "a", "function": {"name": "read_file"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "a",
            "content": "```py\nx = 1\ny = 2\n```",
        },
    ]
    base = service.qwen4_adapter.Qwen4Backend
    monkeypatch.setattr(
        base,
        "prepare",
        lambda self, payload: {
            "decode_options": dict(payload.get("nanoattention_options", {}))
        },
    )
    monkeypatch.setenv("EVONINFER_REQUEST_PROPOSALS", "1")
    monkeypatch.setenv("NANO_FUSED_RUNTIME", "1")
    monkeypatch.setenv("NANO_DFLASH_FIRST_TOOL_EXACT", "1")
    payload = {"messages": messages, "temperature": 0, "tools": [{}]}
    assert backend.prepare(payload)["decode_options"] == {}
    private = {**payload, "nanoattention_options": {"route_probe": False}}
    assert backend.prepare(private)["decode_options"] == {"route_probe": False}
    for explicit in ({"lookup_width": 16}, {"verify_cap": 4}):
        custom = {**payload, "nanoattention_options": explicit}
        assert backend.prepare(custom)["decode_options"] == explicit
    for override in (
        {"temperature": 0.8},
        {"nanoattention_options": {"lookup_width": 0}},
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What value does the file contain?",
                },
                *messages[1:],
            ]
        },
        {
            "messages": [
                *messages[:-1],
                dict(messages[-1], content="File missing"),
            ]
        },
    ):
        assert (
            backend.prepare({**payload, **override})["decode_options"][
                "verify_cap"
            ]
            == 1
        )
    direct = {
        "messages": [
            {"role": "user", "content": "Edit this:\n```py\nx = 1\ny = 2\n```"}
        ]
    }
    assert backend.prepare(direct)["decode_options"] == {}
    monkeypatch.setenv("EVONINFER_REQUEST_PROPOSALS", "0")
    assert backend.prepare(payload)["decode_options"] == {"verify_cap": 1}
    monkeypatch.setenv("EVONINFER_REQUEST_PROPOSALS", "1")
    backend.command = ["nano"]
    assert backend.prepare(payload)["decode_options"] == {"verify_cap": 1}
    backend.use_draft = False
    assert backend.prepare(payload)["decode_options"] == {}


def test_file_edit_resolves_the_correct_parallel_file_observation():
    messages = [
        {"role": "user", "content": "Edit these files"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "function": {"name": "read_file"}},
                {"id": "b", "function": {"name": "list_directory"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "a\nb\nc\nd"},
    ]
    assert not proposals.is_file_edit(messages)
    messages.append(
        {"role": "tool", "tool_call_id": "a", "content": "a\nb\nc\nd"}
    )
    assert proposals.is_file_edit(messages)
    messages[0]["content"] = "把变量重命名为 total"
    assert proposals.is_file_edit(messages)
    messages[1]["tool_calls"] = [None]
    assert not proposals.is_file_edit(messages)


def test_request_proposals_contain_only_generic_protocol_or_supplied_observation():
    from evoninfer.engine.proposals import request_proposal

    plan = {
        "thinking_prefilled": False,
        "reordered_messages": [{"role": "user", "content": "Look up Zurich."}],
        "tools": [
            {
                "function": {
                    "name": "lookup",
                    "parameters": {"required": ["city"]},
                }
            }
        ],
    }
    assert (
        request_proposal(plan)
        == "<tool_call>\n<function=lookup>\n<parameter=city>\n"
    )
    assert request_proposal(dict(plan, thinking_prefilled=True)) == ""
    assert request_proposal(dict(plan, tools=plan["tools"] * 2)) == ""
    tool = dict(
        plan,
        reordered_messages=[{"role": "tool", "content": '{"city":"Zurich"}'}],
    )
    assert request_proposal(tool) == '{"city":"Zurich"}'
    tool["reordered_messages"][0]["content"] = "Read a document."
    assert request_proposal(tool) == ""
