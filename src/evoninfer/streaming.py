"""Encode live generation and its verified final result on both OpenAI routes."""

import json
import time
import uuid

from evoninfer import config, responses


class GenerationFrames:
    """Keep stable response IDs and reconcile live fields with the final message."""

    def __init__(self, route, body, trace):
        self.responses = route == "/v1/responses"
        self.body = body
        self.trace = trace
        self.sent = {"content": [], "reasoning_content": []}
        self.sequence = 0
        suffix = uuid.uuid4().hex
        self.chat = dict(
            id="chatcmpl-" + suffix,
            created=int(time.time()),
            model=config.MODEL,
        )
        self.response_id = "resp_" + suffix
        self.message_id = "msg_" + suffix

    def _events(self, events):
        for name, data in events:
            yield responses.frame(self.sequence, name, data)
            self.sequence += 1

    def _response(self, result):
        return responses.response(
            result,
            self.body,
            response_id=self.response_id,
            message_id=self.message_id,
        )

    def _chat(self, delta=None, finish=None, **extra):
        choices = (
            []
            if delta is None
            else [dict(index=0, delta=delta, finish_reason=finish)]
        )
        event = dict(
            self.chat, object="chat.completion.chunk", choices=choices, **extra
        )
        return (
            "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
        ).encode()

    def start(self):
        if self.responses:
            self.initial = self._response(
                dict(
                    self.chat,
                    choices=[dict(message={"content": ""}, finish_reason=None)],
                    usage=dict(
                        prompt_tokens=0, completion_tokens=0, total_tokens=0
                    ),
                )
            )
            yield from self._events(responses.opening(self.initial))
        else:
            yield self._chat({"role": "assistant"})

    def delta(self, field, text):
        if not text or (self.responses and field != "content"):
            return
        if self.responses:
            if not self.sent[field]:
                item = self.initial["output"][0]
                yield from self._events(
                    responses.text_opening(item, item["content"][0])
                )
            yield from self._events(
                [
                    (
                        "response.output_text.delta",
                        dict(
                            output_index=0,
                            item_id=self.message_id,
                            content_index=0,
                            delta=text,
                            logprobs=[],
                        ),
                    )
                ]
            )
        else:
            yield self._chat({field: text})
        self.sent[field].append(text)

    def finish(self, result):
        choice = result["choices"][0]
        message = choice["message"]
        sent = {key: "".join(parts) for key, parts in self.sent.items()}
        for field, prefix in sent.items():
            if not (message.get(field) or "").startswith(prefix):
                raise ValueError(
                    "Delivered text differs from verified completion"
                )
        if self.responses:
            value = self._response(dict(result, created=self.chat["created"]))
            yield from self._events(
                responses.events(value, opened=True, sent_text=sent["content"])
            )
            return
        for field in ("reasoning_content", "content"):
            tail = (message.get(field) or "")[len(sent[field]) :]
            if tail:
                yield self._chat({field: tail})
        for i, call in enumerate(message.get("tool_calls", [])):
            yield self._chat({"tool_calls": [dict(call, index=i)]})
        yield self._chat({}, choice["finish_reason"])
        if self.body.get("stream_options", {}).get("include_usage"):
            metrics = (
                {"nanoattention": result["nanoattention"]} if self.trace else {}
            )
            yield self._chat(usage=result["usage"], **metrics)
        yield b"data: [DONE]\n\n"
