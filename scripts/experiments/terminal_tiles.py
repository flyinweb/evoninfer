"""Fit complete tool proposals to Qwen's 32-row target verification window."""

from experiments import verified_argument

from evoninfer.vendor.qwen4_tool_protocol import IM_END


def block_width(tokens):
    """Keep the final target block at least three rows for the native hint matcher."""
    if not 3 <= tokens <= 64:
        return None
    if 32 < tokens < 35:
        return tokens - 3
    return min(32, tokens)


def proposal(plan):
    """Offer the model's turn terminator only after a complete tool or JSON value."""
    text = verified_argument.proposal(plan)
    role = plan["reordered_messages"][-1]["role"]
    complete = (role == "user" and text.endswith("\n</tool_call>")) or (
        role == "tool" and text.startswith(("{", "["))
    )
    # The incumbent returns tool content only after parsing a full object or array.
    if complete:
        return text + IM_END
    return text


def install():
    """Change only the experiment's implicit greedy proposals."""
    from evoninfer.engine import backend

    verified_argument.install()
    original = backend.LocalBackend.prepare

    def prepare(self, payload):
        plan = original(self, payload)
        options = plan["decode_options"]
        ids = options.get("hint_ids")
        if (
            ids
            and options.get("hint_width")
            and not payload.get("nanoattention_options")
            and ids[-1] == self.tokenizer.convert_tokens_to_ids(IM_END)
        ):
            width = block_width(len(ids))
            if width is not None:
                plan["decode_options"] = dict(options, hint_width=width)
        return plan

    backend.request_proposal = proposal
    backend.LocalBackend.prepare = prepare
