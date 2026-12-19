"""AX-01/05. Request at most one native action before the first observation."""

import sys
from pathlib import Path
from unittest.mock import patch

import screen_compiled_fields as fields
from check_agent_32k import require


def serial_request(payload):
    """Apply the one-action research profile only to unconfigured first turns."""
    guided = fields.compile_request(payload)
    if guided is payload or "parallel_tool_calls" in payload:
        return guided
    return dict(guided, parallel_tool_calls=False)


def worker():
    """The private reader must receive the policy. Never discard a second call."""
    backend = fields.policy.GgufBackend
    original = backend.prepare_scoped

    def prepare(self, payload, application_id):
        ready = serial_request(payload)
        result = original(self, ready, application_id)
        if ready.get("parallel_tool_calls") is False and result[0].get("tools"):
            require(
                result[0].get("parallel_tool_calls") is False, "Lost call limit"
            )
        return result

    with patch.object(backend, "prepare_scoped", prepare):
        return fields.mixed.worker()


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    with (
        patch.object(fields.mixed, "__file__", __file__),
        patch.object(fields.mixed, "measure", fields.measure),
    ):
        fields.mixed.main("expert", Path(sys.argv[1]))
