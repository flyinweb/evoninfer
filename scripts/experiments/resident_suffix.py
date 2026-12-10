"""Draft the current JSON observation using formatting previously verified in this scope."""

import hashlib
import json
import threading
from collections import OrderedDict

from evoninfer.engine import json_output
from evoninfer.vendor.qwen4_tool_protocol import IM_END

# Store formatting choices only. Each serving process has a bounded table.
FORMATS = (
    ("default", {}),
    ("compact", {"separators": (",", ":")}),
    ("comma-space", {"separators": (", ", ":")}),
    ("colon-space", {"separators": (",", ": ")}),
    ("indent-2", {"indent": 2}),
    ("indent-4", {"indent": 4}),
)
OPTIONS = dict(FORMATS)


def identify(text):
    """Recognize only whitespace and fencing that a model actually produced."""
    if not isinstance(text, str) or not 2 <= len(text) <= 4096:
        return None
    raw = text.strip()
    fence = json_output.FENCE.fullmatch(raw)
    doc = fence[1].strip() if fence else raw
    try:
        value = json.loads(doc)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, (dict, list)):
        return None
    for name, options in FORMATS:
        if doc == json.dumps(value, ensure_ascii=False, **options):
            if fence:
                if raw == f"```json\n{doc}\n```":
                    return name, True
                return None
            return name, False
    return None


def compose(text, style):
    """Serialize only the newly supplied observation, using a bounded style enum."""
    if (
        not isinstance(text, str)
        or not 2 <= len(text) <= 4096
        or IM_END in text
    ):
        return None
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, (dict, list)):
        return None
    if style is None:
        return text.strip() + IM_END
    name, fenced = style
    doc = json.dumps(value, ensure_ascii=False, **OPTIONS[name])
    return (f"```json\n{doc}\n```" if fenced else doc) + IM_END


def install():
    """Enable verified terminal proposals for resident, greedy JSON tool replies."""
    from experiments import joint_verify

    from evoninfer.engine.backend import LocalBackend

    joint_verify.install()
    prepare_base = LocalBackend.prepare
    visible_base = LocalBackend.visible_content
    cache = OrderedDict()
    lock = threading.Lock()

    def key_for(payload):
        scope = payload.get("user")
        if not isinstance(scope, str) or not scope or len(scope) > 4096:
            return None
        return hashlib.sha256(scope.encode()).digest()

    def prepare(self, payload):
        plan = prepare_base(self, payload)
        last = plan["reordered_messages"][-1]
        if (
            last["role"] != "tool"
            or payload.get("nanoattention_options")
            or not json_output.greedy_tool_document(payload)
            or not plan["decode_options"].get("hint_ids")
        ):
            return plan
        with lock:
            style = cache.get(key_for(payload))
        text = compose(last.get("content"), style)
        if text:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if 3 <= len(ids) <= min(48, plan["budget"]):
                plan["decode_options"] = {
                    **plan["decode_options"],
                    "hint_ids": ids,
                    "hint_width": 32,
                }
        return plan

    def visible(self, payload, parsed, stopped):
        result = visible_base(self, payload, parsed, stopped)
        key = key_for(payload)
        if (
            key is not None
            and stopped
            and not parsed.get("tool_calls")
            and payload.get("messages")
            and payload["messages"][-1].get("role") == "tool"
            and json_output.greedy_tool_document(payload)
        ):
            style = identify(parsed.get("content"))
            if style is not None:
                with lock:
                    cache[key] = style
                    cache.move_to_end(key)
                    if len(cache) > 64:
                        cache.popitem(last=False)
        return result

    LocalBackend.prepare = prepare
    LocalBackend.visible_content = visible
