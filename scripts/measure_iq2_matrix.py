"""Check source IQ2 formatting in the five-arm sweep with an opposite edit."""

from contextlib import contextmanager
from unittest.mock import patch

import measure_32k_replay as replay
import measure_agent_32k as study
import measure_iq2_spacing as spacing
from check_agent_32k import require

from evoninfer import memory


def main():
    """Retain the original primary tasks, then test intentional indentation."""
    original = study.server

    @contextmanager
    def server(tier, control, arm):
        with original(tier, control, arm) as client:
            yield client
            if tier != 32:
                return
            require(
                not arm["guard"]["blocked"] and memory.pressure() == 1,
                "Pressure before control",
            )
            case = dict(kind="code", policy="preserve", passed=False, calls=[])
            arm["indentation_control"] = case
            try:
                spacing.run(client, case, lambda: None)
            except Exception as exc:
                case.update(passed=False, error=str(exc)[:150])
            guard = (
                client.get("/nano/diagnostics")
                .raise_for_status()
                .json()["memory_guard"]
            )
            arm["guard"] = guard
            print("IQ2 preserve", case["passed"], case.get("error"), flush=True)
            require(
                not guard["blocked"] and memory.pressure() == 1,
                "Pressure after control",
            )

    with patch.object(study, "server", server):
        replay.main()


if __name__ == "__main__":
    main()
