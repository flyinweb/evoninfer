"""Measure the cold-32k CLI on a physical 16 GiB Mac without overriding detection."""

import sys
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS
from check_32k_cold import arm_metrics
from check_agent_32k import require, validate_case
from measure_32k_cold import verify
from perf_journal import save

from evoninfer import hardware, memory


def physical(host):
    """Exclude higher-memory machines even if they impose a 12 GiB engine limit."""
    require(
        host["ram_bytes"] == 16 << 30
        and host["arch"] == "arm64"
        and host["os"].startswith("macOS ")
        and (host["gpu_cores"] or 0) > 0,
        "This test requires a physical 16 GiB Apple silicon Mac.",
    )


def rates(data):
    """Keep the standalone Agent denominator independent of Code."""
    physical(data["host"])
    require(
        data["schema"] == "evoninfer.physical-cold-32k.v1"
        and len(data["arms"]) == 2,
        "Expected two independent cold launches",
    )
    results = []
    for arm in data["arms"]:
        require(
            arm["width"] == 2048 and arm["simulated_ram"] is False,
            "Wrong physical configuration",
        )
        _, wall, output = arm_metrics(arm, data["host"])
        agent = validate_case(arm["cases"][0])
        results.append((agent["tokens"] / agent["wall_s"], output / wall))
    require(
        len({arm["startup"]["runtime_id"] for arm in data["arms"]}) == 2,
        "Expected a new runtime per repetition",
    )
    return results


def main(output):
    """Record both successes and failed tasks before calculating throughput."""
    host = hardware.identity()
    physical(host)
    require(not output.exists(), "Choose a fresh output path")
    data = dict(schema="evoninfer.physical-cold-32k.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for _ in range(2):
        arm = dict(
            tier=16,
            control=False,
            simulated_ram=False,
            experimental_window=True,
            width=2048,
            cases=[],
        )
        data["arms"].append(arm)
        persist()
        try:
            require(memory.pressure() == 1, "Pressure before launch")
            # Reuse the frozen isolation and streaming client. The worker
            # entry point below forwards flags directly to the source CLI.
            with (
                patch.object(study, "__file__", __file__),
                study.server(16, False, arm) as client,
            ):
                verify(2048)
                arm["verified_process"] = True
                for kind in KINDS:
                    case = dict(kind=kind, passed=False, calls=[])
                    arm["cases"].append(case)
                    persist()
                    try:
                        study.run_case(client, case, persist)
                        validate_case(case)
                    except Exception as exc:
                        case.update(passed=False, error=str(exc)[:160])
                    persist()
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    arm["guard"] = guard
                    persist()
                    require(
                        not guard["blocked"] and memory.pressure() == 1,
                        "Memory guard or system pressure",
                    )
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            persist()
            break
    try:
        result = rates(data)
    except (KeyError, ValueError, TypeError) as exc:
        print("Unqualified:", exc)
        return
    for index, (agent, pooled) in enumerate(result, 1):
        print(
            f"Launch {index} · Agent {agent:.3f} · Agent + Code {pooled:.3f} output tok/s"
        )
    print(
        "Agent target met on both launches"
        if all(a >= 30 for a, _ in result)
        else "Below the Agent target"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-host"]:
        try:
            physical(hardware.identity())
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        raise SystemExit(0)
    if sys.argv[1:2] == ["--worker"]:
        from evoninfer import cli

        physical(hardware.identity())
        raise SystemExit(
            cli.main(
                [
                    *sys.argv[3:],
                    "--gguf-prefill",
                    "cold-32k",
                    "--total-mib",
                    "12288",
                ]
            )
        )
    main(Path(sys.argv[1]))
