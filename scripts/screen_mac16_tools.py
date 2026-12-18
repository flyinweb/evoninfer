"""Grade frozen tool actions on the surviving readers and native Q4 reference."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
import measure_mac_tools as tools
import screen_mac16
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save

from evoninfer import hardware, memory
from evoninfer.client import calls


def evaluate(client, arm, persist, model, *, guarded=True):
    """Compare exact argument types, list order and omissions without executing tools."""
    for key, original, expected in tools.items():
        body = dict(original, model=model, stream=False)
        row = dict(id=key, input_sha256=fingerprint(body), passed=False)
        arm["cases"].append(row)
        persist()
        try:
            result = client.post("/v1/chat/completions", json=body)
            choice = result.raise_for_status().json()["choices"][0]
            batch = calls(choice["message"])
            row["actions"] = [[fn, args] for _, fn, args in batch]
            row["reason"] = (
                tools.grade(batch, expected)
                if choice["finish_reason"] == "tool_calls"
                else "no-tool-finish"
            )
            row["passed"] = row["reason"] == "pass"
        except Exception as exc:
            row["reason"] = type(exc).__name__
        persist()
        if guarded:
            guard = (
                client.get("/nano/diagnostics")
                .raise_for_status()
                .json()["memory_guard"]
            )
            arm["guard"] = guard
            require(
                not guard["blocked"]
                and 0
                < guard["peak_bytes"]
                <= guard["limit_bytes"]
                == (arm["tier"] * 3 // 4) << 30,
                "Memory guard",
            )
        require(memory.pressure() == 1, "System pressure")
    print(
        arm["name"],
        sum(r["passed"] for r in arm["cases"]),
        "of",
        len(arm["cases"]),
        flush=True,
    )


def main(output):
    """Use the product API with one clean server and 32K window per arm."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38,
        "Wrong host or output",
    )
    data = dict(
        schema="evoninfer.mac16-tools.v1",
        host=host,
        revision=tools.REVISION,
        arms=[],
    )

    def persist():
        save(output, data)

    for name in ("iq1-compact", "iq1-draft", "q4-reference"):
        require(memory.pressure() == 1, "System pressure")
        reference = name == "q4-reference"
        tier = 64 if reference else 16
        arm = dict(name=name, tier=tier, simulated_ram=True, cases=[])
        data["arms"].append(arm)
        persist()
        try:
            with (
                patch.dict(os.environ, SCREEN_MAC16=name),
                screen_mac16.server(
                    __file__,
                    tier,
                    reference,
                    arm,
                    expected_draft=name == "iq1-draft",
                ) as client,
            ):
                active = arm["startup"]["active"]
                require(
                    active["engine_provider"]
                    == ("nanoattention-metal" if reference else "llama-cpp")
                    and active["weights"]
                    == ("MLX Q4" if reference else "GGUF UD-IQ1_S"),
                    "Unexpected active reader",
                )
                evaluate(client, arm, persist, "qwen4-35b-a3b")
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print(name, arm["error"], flush=True)
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        if os.environ["SCREEN_MAC16"] == "q4-reference":
            raise SystemExit(study.worker())
        raise SystemExit(screen_mac16.worker())
    main(Path(sys.argv[1]))
