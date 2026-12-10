"""Let the first target token choose a format for a verified JSON suggestion."""

import json
import os
from pathlib import Path

from experiments import verified_argument

from evoninfer.engine import json_output
from evoninfer.vendor.qwen4_tool_protocol import IM_END


def alternatives(text, primary, encode, budget):
    """Keep up to three distinct first tokens for the same supplied JSON value."""
    limit = min(64, budget)
    if (
        not isinstance(text, str)
        or not 2 <= len(text) <= 4096
        or IM_END in text
        or not 3 <= len(primary) <= limit
        or not json_output.is_document(text)
    ):
        return []
    value = json.loads(text)
    if not isinstance(value, (dict, list)):
        return []
    raw = text.strip()
    candidates = (
        json.dumps(value, indent=2, ensure_ascii=False),
        "```json\n" + raw + "\n```",
        "\n" + raw,
        json.dumps(value, separators=(",", ":"), ensure_ascii=False),
    )
    seen = {primary[0]}
    result = []
    for candidate in candidates:
        ids = encode(candidate, add_special_tokens=False)
        if 3 <= len(ids) <= limit and ids[0] not in seen:
            seen.add(ids[0])
            result.append(ids)
            if len(result) == 3:
                break
    return result


def install():
    """Use only ordinary verified decoding and record target choices as counts."""
    from evoninfer.engine.backend import LocalBackend
    from evoninfer.engine.sessions import ConversationPool

    verified_argument.install()
    previous_prepare = LocalBackend.prepare
    previous_observe = ConversationPool.observe_native
    log = Path(os.environ["EVONINFER_HOME"]) / "format-counters.jsonl"

    def prepare(self, payload):
        plan = previous_prepare(self, payload)
        last = plan["reordered_messages"][-1]
        decode = plan["decode_options"]
        if (
            last["role"] == "tool"
            and not payload.get("nanoattention_options")
            and json_output.greedy_tool_document(payload)
            and not plan["thinking_prefilled"]
            and not decode.get("hint_after_start")
            and decode.get("hint_ids")
        ):
            choices = alternatives(
                last.get("content"),
                decode["hint_ids"],
                self.tokenizer.encode,
                plan["budget"],
            )
            if choices:
                plan["decode_options"] = dict(decode, hint_alternatives=choices)
        return plan

    def observe(self, reply):
        previous_observe(self, reply)
        if reply.get("hint_anchor_count", 0):
            with log.open("a") as out:
                print(
                    json.dumps(
                        {
                            name: reply[name]
                            for name in (
                                "hint_anchor_count",
                                "hint_anchor_choice",
                                "hint_rounds",
                                "hint_accepted",
                                "prefill_seconds",
                                "decode_seconds",
                            )
                        }
                    ),
                    file=out,
                )

    LocalBackend.prepare = prepare
    ConversationPool.observe_native = observe
