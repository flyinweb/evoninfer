"""Build speculative proposals from verified turns of the same conversation."""

import difflib
import json
import re


def code_lookup(payload):
    """Route multiline code, patches and file observations to exact span lookup."""
    messages = payload.get("messages")
    tuning = payload.get("nanoattention_options", {})
    if (
        not isinstance(messages, list)
        or not messages
        or not isinstance(messages[-1], dict)
        or not isinstance(tuning, dict)
        or tuning.keys() - {"fit_output_to_context", "route_probe"}
        or payload.get("temperature", 0) != 0
        or payload.get("response_format")
    ):
        return False
    last = messages[-1]
    text = last.get("content")
    if last.get("role") not in ("tool", "user") or not isinstance(text, str):
        return False
    sample = text[-16384:]
    if sample.count("\n") < 3:
        return False
    if sample.count("```") >= 2 or "\n@@ " in sample:
        return True
    if last["role"] != "tool":
        return False
    name = last.get("name")
    if not name and last.get("tool_call_id"):
        _, _, _, name = workflow_step(messages, len(messages) - 1)
    return name in ("read_file", "read", "get_file_contents")


def workflow_step(messages, position):
    """Identify the user request and ordered tool calls leading to this observation."""
    observation = messages[position]
    batches = []
    tool_name = observation.get("name")
    for i in range(position - 1, -1, -1):
        msg = messages[i]
        if not isinstance(msg, dict):
            break
        if msg.get("role") == "user":
            return i, msg.get("content"), tuple(reversed(batches)), tool_name
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        calls = msg["tool_calls"]
        if not isinstance(calls, list) or not all(
            isinstance(c, dict) and isinstance(c.get("function"), dict)
            for c in calls
        ):
            break
        names = tuple(c.get("function", {}).get("name") for c in calls)
        if not batches and not tool_name:
            call_id = observation.get("tool_call_id")
            tool_name = next(
                (
                    n
                    for c, n in zip(calls, names, strict=True)
                    if call_id and c.get("id") == call_id
                ),
                None,
            )
            if not tool_name and len(names) == 1:
                tool_name = names[0]
        batches.append(names)
    return None, None, (), None


def _observation_edits(previous, current):
    """Map unambiguous string values in matching flat tool-result objects."""
    try:
        old, new = json.loads(previous), json.loads(current)
    except (ValueError, TypeError, RecursionError):
        return None
    if (
        not isinstance(old, dict)
        or not old
        or not isinstance(new, dict)
        or old.keys() != new.keys()
        or any(
            not isinstance(old[k], str) or not isinstance(new[k], str)
            for k in old
        )
    ):
        return None
    pairs = {}
    for key, before in old.items():
        after = new[key]
        if (
            not before.strip()
            or not after.strip()
            or max(len(before), len(after)) > 160
        ):
            return None
        if pairs.get(before, after) != after:
            return None
        pairs[before] = after
    return {before: after for before, after in pairs.items() if before != after}


def edit_proposal(plan, *, allow_structured_history=False):
    """Draft from a previous turn of this conversation, adjusting values found in the new input."""
    messages = plan["reordered_messages"]
    current = messages[-1]
    text = current.get("content")
    if (
        current.get("role") not in ("tool", "user")
        or not isinstance(text, str)
        or len(text) > 8192
    ):
        return ""
    current_step = (
        workflow_step(messages, len(messages) - 1)
        if current["role"] == "tool"
        else None
    )
    if current_step and (not current_step[2] or not current_step[3]):
        return ""
    tokens = re.findall(r"\w+|\W", text)
    best_score = 0.80
    best = ""
    matched_fields = False
    for index, raw in list(plan.get("verified_raw", {}).items())[-8:][::-1]:
        if index < 1:
            continue
        earlier = messages[index - 1]
        old_text = earlier.get("content")
        if (
            earlier.get("role") != current["role"]
            or not isinstance(old_text, str)
            or len(old_text) > 8192
        ):
            continue
        if current_step:
            previous_reply = messages[index]
            if previous_reply.get("role") != "assistant" or previous_reply.get(
                "tool_calls"
            ):
                continue
            earlier_step = workflow_step(messages, index - 1)
            if (
                earlier_step[0] == current_step[0]
                or earlier_step[2:] != current_step[2:]
            ):
                continue
            previous_goal, current_goal = earlier_step[1], current_step[1]
            if (
                not isinstance(previous_goal, str)
                or not isinstance(current_goal, str)
                or max(len(previous_goal), len(current_goal)) > 8192
            ):
                continue
            goals = difflib.SequenceMatcher(
                None, previous_goal.split(), current_goal.split()
            )
            if goals.quick_ratio() < 0.80 or goals.ratio() < 0.80:
                continue
        old = re.findall(r"\w+|\W", old_text)
        diff = difflib.SequenceMatcher(None, old, tokens, autojunk=True)
        structured = (
            _observation_edits(old_text, text)
            if allow_structured_history and current_step
            else None
        )
        if matched_fields and structured is None:
            continue
        new_field_match = structured is not None and not matched_fields
        if not new_field_match and diff.quick_ratio() <= best_score:
            continue
        score = diff.ratio()
        if not new_field_match and score <= best_score:
            continue
        edits = {}
        for kind, old_start, old_end, new_start, new_end in diff.get_opcodes():
            if kind != "replace":
                continue
            before, after = (
                "".join(old[old_start:old_end]),
                "".join(tokens[new_start:new_end]),
            )
            if (
                before.strip()
                and after.strip()
                and max(len(before), len(after)) <= 160
            ):
                edits[before] = (
                    after if edits.get(before, after) == after else None
                )
        replacements = {k: v for k, v in edits.items() if v is not None}
        if structured is not None:
            replacements.update(structured)
        candidate = raw[:8192]
        if current_step and plan.get("thinking_prefilled"):
            close = candidate.find("</think>")
            if close < 0:
                continue
            if structured is None:
                candidate = candidate[close:]
        if replacements:
            alternatives = "|".join(
                re.escape(x)
                for x in sorted(replacements, key=len, reverse=True)
            )
            candidate = re.sub(
                alternatives,
                lambda match, edits=replacements: edits[match.group()],
                candidate,
            )
        best_score, best = score, candidate
        matched_fields = structured is not None
    return best


def request_proposal(plan):
    """Propose protocol text already present in a greedy tool request."""
    if plan["thinking_prefilled"]:
        return ""
    messages = plan["reordered_messages"]
    last = messages[-1]
    if last["role"] == "tool":
        text = last.get("content")
        if not isinstance(text, str) or not 2 <= len(text) <= 4096:
            return ""
        # The target checks every proposed row. Never return observation text
        # directly, including for a tool whose result is itself valid JSON.
        try:
            document = json.loads(text)
        except (ValueError, RecursionError):
            return ""
        if isinstance(document, (dict, list)):
            return text.strip()
    if last["role"] == "user" and len(plan["tools"]) == 1:
        function = plan["tools"][0]["function"]
        name = function["name"]
        required = function.get("parameters", {}).get("required", [])
        if isinstance(name, str) and re.fullmatch(
            r"[A-Za-z_][A-Za-z_0-9.-]{0,63}", name
        ):
            prefix = f"<tool_call>\n<function={name}>\n"
            if (
                isinstance(required, list)
                and len(required) == 1
                and isinstance(required[0], str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.-]{0,63}", required[0])
            ):
                prefix += f"<parameter={required[0]}>\n"
            return prefix
    return ""
