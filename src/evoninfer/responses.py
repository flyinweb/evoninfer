"""Stateless OpenAI Responses translation and typed streaming events."""

import json
import uuid

from evoninfer.http import RequestError


def _text(parts):
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list) or not all(
        isinstance(p, dict)
        and p.get("type") in ("input_text", "output_text", "text")
        and isinstance(p.get("text"), str)
        for p in parts
    ):
        raise RequestError("Only text content parts are supported")
    return "".join(p["text"] for p in parts)


def chat_payload(body):
    """Translate messages and explicit tool history into the native chat format."""
    if (
        body.get("previous_response_id")
        or body.get("store")
        or body.get("background")
    ):
        raise RequestError(
            "Use store=false and replay input items for stateless responses"
        )
    text = body.get("text") or {}
    if not isinstance(text, dict):
        raise RequestError("Expected text to be an object")
    fmt = text.get("format")
    if fmt is not None and (
        not isinstance(fmt, dict)
        or (
            fmt not in ({"type": "text"}, {"type": "json_object"})
            and fmt.get("type") != "json_schema"
        )
    ):
        raise RequestError(
            "Supported output formats are text, json_object and json_schema"
        )
    result = {
        k: body[k]
        for k in (
            "model",
            "stream",
            "temperature",
            "top_p",
            "parallel_tool_calls",
            "prompt_cache_key",
            "user",
        )
        if k in body
    }
    if fmt == {"type": "json_object"}:
        result["response_format"] = fmt
    elif fmt and fmt.get("type") == "json_schema":
        result["response_format"] = {
            "type": "json_schema",
            "json_schema": {k: v for k, v in fmt.items() if k != "type"},
        }
    if "max_output_tokens" in body:
        result["max_completion_tokens"] = body["max_output_tokens"]
    if (
        "reasoning" in body
        and body["reasoning"]
        and body["reasoning"].get("effort")
    ):
        effort = body["reasoning"]["effort"]
        result["reasoning_effort"] = "off" if effort == "none" else effort
    messages = []
    if body.get("instructions"):
        messages.append(
            {"role": "system", "content": _text(body["instructions"])}
        )
    items = body.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list) or not items:
        raise RequestError("Provide text or a nonempty input array")
    for item in items:
        if not isinstance(item, dict):
            raise RequestError("Invalid input item")
        kind = item.get("type", "message")
        if kind == "message" and item.get("role") in (
            "system",
            "developer",
            "user",
            "assistant",
        ):
            role = item["role"]
            messages.append(
                {
                    "role": "system" if role == "developer" else role,
                    "content": _text(item.get("content")),
                }
            )
        elif kind == "function_call" and all(
            isinstance(item.get(k), str) and item[k]
            for k in ("call_id", "name", "arguments")
        ):
            call = {
                "id": item["call_id"],
                "type": "function",
                "function": {
                    "name": item["name"],
                    "arguments": item["arguments"],
                },
            }
            if messages and messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append(
                    {"role": "assistant", "content": "", "tool_calls": [call]}
                )
        elif kind == "function_call_output" and isinstance(
            item.get("call_id"), str
        ):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": _text(item.get("output")),
                }
            )
        else:
            raise RequestError("Unsupported input item")
    result["messages"] = messages
    tools = body.get("tools", [])
    if not isinstance(tools, list) or any(
        not isinstance(t, dict) or t.get("type") != "function" for t in tools
    ):
        raise RequestError("Only function tools are supported")
    result["tools"] = [
        {
            "type": "function",
            "function": {k: v for k, v in t.items() if k != "type"},
        }
        for t in tools
    ]
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if choice.get("type") != "function" or not isinstance(
            choice.get("name"), str
        ):
            raise RequestError("Invalid function tool choice")
        choice = {"type": "function", "function": {"name": choice["name"]}}
    result["tool_choice"] = choice
    return result


def response(result, request, *, response_id=None, message_id=None):
    """Build the SDK response object from one completed native call."""
    choice = result["choices"][0]
    message = choice["message"]
    output = []
    incomplete = choice["finish_reason"] == "length"
    status = "incomplete" if incomplete else "completed"
    if message.get("content") or not message.get("tool_calls"):
        output.append(
            dict(
                type="message",
                id=message_id or "msg_" + uuid.uuid4().hex,
                role="assistant",
                status=status,
                content=[
                    dict(
                        type="output_text",
                        text=message.get("content") or "",
                        annotations=[],
                    )
                ],
            )
        )
    for call in message.get("tool_calls", []):
        output.append(
            dict(
                type="function_call",
                id="fc_" + uuid.uuid4().hex,
                call_id=call["id"],
                status="completed",
                **call["function"],
            )
        )
    usage = result["usage"]
    return dict(
        id=response_id or "resp_" + uuid.uuid4().hex,
        object="response",
        created_at=result["created"],
        model=result["model"],
        status=status,
        output=output,
        error=None,
        incomplete_details={"reason": "max_output_tokens"}
        if incomplete
        else None,
        parallel_tool_calls=request.get("parallel_tool_calls", True),
        store=False,
        tools=request.get("tools", []),
        tool_choice=request.get("tool_choice", "auto"),
        temperature=request.get("temperature", 0),
        top_p=request.get("top_p", 1),
        instructions=request.get("instructions"),
        max_output_tokens=request.get("max_output_tokens"),
        reasoning=request.get("reasoning"),
        metadata=request.get("metadata", {}),
        text=request.get("text", {"format": {"type": "text"}}),
        usage=dict(
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            input_tokens_details={
                "cached_tokens": int(
                    usage.get("prompt_tokens_details", {}).get(
                        "cached_tokens", 0
                    )
                )
            },
            output_tokens_details=usage.get("completion_tokens_details"),
        ),
    )


def opening(obj):
    """Open the response before the first decoded token."""
    started = dict(
        obj,
        status="in_progress",
        output=[],
        usage=None,
        incomplete_details=None,
    )
    yield "response.created", {"response": started}
    yield "response.in_progress", {"response": started}


def text_opening(item, part, index=0):
    """Introduce a message and its text part before the first delta."""
    yield (
        "response.output_item.added",
        dict(
            output_index=index,
            item=dict(item, status="in_progress", content=[]),
        ),
    )
    yield (
        "response.content_part.added",
        dict(
            output_index=index,
            item_id=item["id"],
            content_index=0,
            part=dict(part, text=""),
        ),
    )


def events(obj, *, opened=False, sent_text=""):
    """Finish each item, emitting only text that has yet to reach the client."""
    if not opened:
        yield from opening(obj)
    for i, item in enumerate(obj["output"]):
        fields = dict(output_index=i, item_id=item["id"])
        if item["type"] == "message":
            if not sent_text:
                yield from text_opening(item, item["content"][0], i)
            for j, part in enumerate(item["content"]):
                loc = dict(fields, content_index=j)
                if not part["text"].startswith(sent_text):
                    raise ValueError(
                        "Delivered text differs from final response"
                    )
                tail = part["text"][len(sent_text) :]
                if tail:
                    yield (
                        "response.output_text.delta",
                        dict(loc, delta=tail, logprobs=[]),
                    )
                yield (
                    "response.output_text.done",
                    dict(loc, text=part["text"], logprobs=[]),
                )
                yield "response.content_part.done", dict(loc, part=part)
        else:
            yield (
                "response.output_item.added",
                dict(
                    output_index=i,
                    item=dict(item, status="in_progress", arguments=""),
                ),
            )
            yield (
                "response.function_call_arguments.delta",
                dict(fields, delta=item["arguments"]),
            )
            yield (
                "response.function_call_arguments.done",
                dict(fields, arguments=item["arguments"], name=item["name"]),
            )
        yield "response.output_item.done", dict(output_index=i, item=item)
    yield "response." + obj["status"], {"response": obj}


def frame(sequence, name, data):
    """Serialize one numbered Responses event."""
    return (
        "event: "
        + name
        + "\ndata: "
        + json.dumps(
            dict(data, type=name, sequence_number=sequence), ensure_ascii=False
        )
        + "\n\n"
    ).encode()


def stream_frames(result):
    """Encode typed OpenAI Responses stream frames."""
    for sequence, (name, data) in enumerate(events(result)):
        yield frame(sequence, name, data)
