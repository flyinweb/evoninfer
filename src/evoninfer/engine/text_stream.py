"""Decode committed Qwen tokens without exposing template or tool markup."""

from evoninfer.vendor import qwen4_tool_protocol as protocol

MARKERS = (
    protocol.THINK_OPEN,
    protocol.THINK_CLOSE,
    protocol.TOOL_OPEN,
    protocol.TOOL_CLOSE,
    protocol.IM_END,
    protocol.ENDOFTEXT,
)


class CommittedText:
    """Publish stable text prefixes and leave structured tails to the final parser."""

    def __init__(self, tokenizer, eos, thinking, emit):
        from tokenizers.decoders import DecodeStream

        self.decoder = DecodeStream(skip_special_tokens=False)
        self.tokenizer = tokenizer.backend_tokenizer
        self.eos = eos
        self.emit = emit
        self.prefilled = thinking
        self.thinking = thinking
        self.at_start = True
        self.pending = ""
        self.deferred = False
        self.published = False

    def token(self, token):
        if self.deferred or token in self.eos:
            return
        chunk = self.decoder.step(self.tokenizer, token)
        if chunk:
            self.feed(chunk)

    def _text(self, text):
        if text:
            self.emit("reasoning_content" if self.thinking else "content", text)
            self.at_start = False
            self.published = True

    def feed(self, chunk):
        self.pending += chunk
        while self.pending and not self.deferred:
            head, sep, tail = self.pending.partition("<")
            self._text(head)
            self.pending = sep + tail
            if not sep:
                return
            marker = next(
                (m for m in MARKERS if self.pending.startswith(m)), None
            )
            if marker is None:
                if any(m.startswith(self.pending) for m in MARKERS):
                    return
                self._text("<")
                self.pending = tail
                continue
            self.pending = self.pending[len(marker) :]
            if marker in (protocol.IM_END, protocol.ENDOFTEXT):
                continue
            if marker == protocol.THINK_OPEN and (
                self.at_start or (not self.prefilled and not self.thinking)
            ):
                self.thinking = True
            elif marker == protocol.THINK_CLOSE and self.thinking:
                self.thinking = False
            else:
                # Final validation determines whether the remainder contains a
                # tool call, ordinary text, or an incomplete structured reply.
                self.deferred = True
            self.at_start = False
