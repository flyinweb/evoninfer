"""Measure a schema-first tool instruction on either IQ1 pack."""

import sys
from pathlib import Path
from unittest.mock import patch

import screen_mixed_tools as mixed

from evoninfer.engine.gguf import GgufBackend

GUIDANCE = (
    "Use a provided function when it directly fulfills the request. "
    "Choose the most specific matching function. Call it once, without "
    "unrelated preparatory actions or an explanation of how to call it. "
    "Use the exact JSON types in its schema. Supply all required arguments. "
    "Omit optional arguments unless requested or implied by the user. "
    "Do not invent missing facts. Ask for clarification if information "
    "needed to proceed safely is missing."
)


def guide(payload):
    """Respect caller instructions and leave unrelated requests untouched."""
    messages = payload["messages"]
    if (
        not payload.get("tools")
        or payload.get("tool_choice", "auto") != "auto"
        or len(messages) != 1
        or messages[0]["role"] != "user"
    ):
        return payload
    return dict(
        payload, messages=[dict(role="system", content=GUIDANCE), *messages]
    )


def worker():
    """Inject only the generic policy before chat template rendering."""
    original = GgufBackend.prepare_scoped

    def prepare(self, payload, application_id):
        return original(self, guide(payload), application_id)

    with patch.object(GgufBackend, "prepare_scoped", prepare):
        return mixed.worker()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    with patch.object(mixed, "__file__", __file__):
        mixed.main(
            sys.argv[2] if len(sys.argv) == 3 else "control", Path(sys.argv[1])
        )
