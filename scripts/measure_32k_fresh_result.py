"""Check whether a long cached Q4 request reports the latest external result."""

import sys
from pathlib import Path
from unittest.mock import patch

import check_agent_32k as grade
import measure_agent_32k as study
from agent_32k_cases import fingerprint, fixture, payload, sha
from check_agent_32k import require
from perf_journal import save

from evoninfer import hardware, memory

TICKET = "CI-78163"
STATES = ("pending", "failed", "passed")


def changed_fixture(kind):
    """Swap the release and ticket, keeping the surrounding repository intact."""
    require(kind == "agent", "Expected Agent")
    messages, tools = fixture(kind)
    text = messages[1]["content"]
    require(text.count("CI-94217") == 1, "Unexpected original fixture")
    messages[1]["content"] = text.replace("CI-94217", TICKET).replace(
        "silver-lake", "copper-hill"
    )
    return messages, tools


def result(index):
    """Issue a different receipt for every new observation of the same ticket."""

    def read(kind, name, args):
        require(
            kind == "agent"
            and name == "read_ci_run"
            and args == {"ticket": TICKET},
            "Wrong ticket or tool",
        )
        return {
            "status": STATES[index],
            "receipt": sha(f"{TICKET}/{index}")[:12],
        }

    return read


def validate(case, index):
    """Reconstruct the observation independently of the model response."""
    digest = fingerprint(payload("agent", *changed_fixture("agent")))
    with patch.object(grade, "apply", result(index)):
        grade.validate_turns(case, digest)
    hit = case["calls"][0]["cached"]
    require(hit >= 24000 if index else hit == 0, "Wrong reuse class")


def main(output):
    """Keep tool responses outside the inference process until the actual call."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30),
        "Expected a fresh path on the reference Mac",
    )
    data = dict(schema="evoninfer.fresh-result.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for tier in (64, 96):
        arm = dict(
            tier=tier,
            control=False,
            simulated_ram=tier == 64,
            experimental_window=False,
            cases=[],
        )
        data["arms"].append(arm)
        persist()
        try:
            require(memory.pressure() == 1, "Pressure before launch")
            with study.server(tier, False, arm) as client:
                for index, state in enumerate(STATES):
                    case = dict(
                        kind="agent", state=state, passed=False, calls=[]
                    )
                    arm["cases"].append(case)
                    persist()
                    try:
                        with (
                            patch.object(study, "fixture", changed_fixture),
                            patch.object(study, "apply", result(index)),
                        ):
                            study.run_case(client, case, persist)
                        validate(case, index)
                    except Exception as exc:
                        case.update(passed=False, error=str(exc)[:160])
                    persist()
                    print(
                        tier,
                        state,
                        case["passed"],
                        case.get("error", ""),
                        [c.get("cached") for c in case["calls"]],
                        flush=True,
                    )
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    arm["guard"] = guard
                    persist()
                    require(
                        not guard["blocked"] and memory.pressure() == 1,
                        "Pressure during test",
                    )
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            persist()
            break


if __name__ == "__main__":
    main(Path(sys.argv[1]))
