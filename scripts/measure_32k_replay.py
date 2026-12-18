"""Run the full 32K matrix and keep additional native replay grades separate."""

from contextlib import contextmanager
from unittest.mock import patch

import measure_agent_32k as study
from check_agent_32k import require, validate_case

from evoninfer import memory


def main():
    """Replay a completed task without allowing a replay to replace its verdict."""
    original_server = study.server
    original_case = study.run_case

    @contextmanager
    def server(tier, control, arm):
        with original_server(tier, control, arm) as client:
            if tier < 64 or control:
                yield client
                return

            def repeat(client, case, save):
                try:
                    original_case(client, case, save)
                    validate_case(case)
                    require(
                        case["calls"][0]["cached"] == 0, "expected cold task"
                    )
                except Exception:
                    case["passed"] = False
                    raise
                finally:
                    save()
                for index in range(2):
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    if guard["blocked"] or memory.pressure() != 1:
                        raise ValueError("pressure before replay")
                    probe = dict(kind=case["kind"], passed=False, calls=[])
                    case.setdefault("replays", []).append(probe)
                    save()
                    try:
                        original_case(client, probe, save)
                        validate_case(probe)
                        require(
                            probe["calls"][0]["cached"] >= 24000,
                            "expected long restore",
                        )
                    except Exception as exc:
                        probe.update(passed=False, error=str(exc)[:160])
                    save()
                    print(
                        "Replay",
                        tier,
                        case["kind"],
                        index + 1,
                        probe["passed"],
                        probe.get("error", ""),
                        [c.get("cached") for c in probe["calls"]],
                        flush=True,
                    )

            with patch.object(study, "run_case", repeat):
                yield client

    with patch.object(study, "server", server):
        study.main()


if __name__ == "__main__":
    main()
