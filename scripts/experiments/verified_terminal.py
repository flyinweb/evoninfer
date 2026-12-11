"""Enable verified two-row tool endings for implicit greedy requests."""

from experiments import verified_argument

from evoninfer.vendor.qwen4_tool_protocol import IM_END


def proposal(plan):
    """Offer EOS only after an entire user-supplied tool-call proposal."""
    text = verified_argument.proposal(plan)
    if plan["reordered_messages"][-1]["role"] == "user" and text.endswith(
        "\n</tool_call>"
    ):
        return text + IM_END
    return text


def install(short_tail):
    """Select marker-only or native pair verification in one research service."""
    from evoninfer.engine import backend

    verified_argument.install()
    backend.request_proposal = proposal
    if not short_tail:
        return
    ordinary = backend.LocalBackend.prepare

    def prepare(self, payload):
        plan = ordinary(self, payload)
        options = plan["decode_options"]
        ids = options.get("hint_ids")
        if (
            payload.get("temperature") == 0
            and not payload.get("nanoattention_options")
            and plan["reordered_messages"][-1]["role"] == "user"
            and ids
            and ids[-1] == self.tokenizer.convert_tokens_to_ids(IM_END)
        ):
            plan["decode_options"] = dict(options, short_terminal_hint=True)
        return plan

    backend.LocalBackend.prepare = prepare
