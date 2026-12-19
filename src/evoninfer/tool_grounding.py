"""Experimental first-turn policy for local tool requests."""

GROUNDING = (
    "Select the most specific function that directly answers the request. "
    "Use one call for one objective. Background details are not extra tasks. "
    "Before calling, check each argument against the user's words and the "
    "parameter description. Preserve names, quoted strings and casing without "
    "expanding or abbreviating them. Use the schema's exact types, units, "
    "formats and enum values. Include required fields and any optional fields "
    "specified by the user. Omit unspecified options. Never invent facts. "
    "When essential information is missing, ask for it. If no tool fits, "
    "answer without calling. Do not perform an action when the user only "
    "asks for information about it."
)


def grounded_request(payload):
    """Add a stable prefix to unprompted auto requests without mutating input."""
    messages = payload["messages"]
    if (
        not payload.get("tools")
        or payload.get("tool_choice", "auto") != "auto"
        or payload.get("response_format")
        or len(messages) != 1
        or messages[0]["role"] != "user"
    ):
        return payload
    system = {"role": "system", "content": GROUNDING}
    return dict(payload, messages=[system, *messages])
