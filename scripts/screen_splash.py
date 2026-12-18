"""Exercise a local full Splash server without treating Metal bytes as RSS."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import measure_agent_32k as study
import screen_mac16_tools
from agent_32k_cases import KINDS, WINDOW, fingerprint, fixture, payload
from check_agent_32k import require, validate_turns
from perf_journal import save

from evoninfer import hardware, memory


def merge_calls(parts):
    """Assemble Splash's indexed argument deltas without altering the model's JSON."""
    calls = []
    for part in parts:
        fn = part["function"]
        if part.get("id"):
            calls.append(dict(part, function=dict(fn)))
        else:
            require(
                len(calls) == 1 and not fn.get("name"), "Unbound tool fragment"
            )
            calls[0]["function"]["arguments"] = (
                calls[0]["function"].get("arguments", "") + fn["arguments"]
            )
    return calls


def identify(client, model):
    """Refuse aliases, shorter contexts and servers that do not identify as Splash."""
    rows = client.get("/v1/models").raise_for_status().json()["data"]
    require(
        any(
            row.get("owned_by") == "splash"
            and row.get("id") == model
            and not row.get("root")
            and row.get("max_model_len") == WINDOW
            for row in rows
        ),
        "Expected the requested full Splash model with an effective 32K window",
    )


def measure(client, model, output):
    """Run frozen tasks, then the paired tool slice. No generated code is executed."""
    host = hardware.identity()
    require(not output.exists(), "Choose a new ledger")
    data = dict(
        schema="evoninfer.splash-screen.v1",
        host=host,
        model=model,
        combined_resident_bytes=None,
        cases=[],
        tools=dict(name=model, cases=[]),
    )

    def persist():
        save(output, data)

    def check():
        require(memory.pressure() == 1, "System pressure")
        status = client.get("/status").raise_for_status().json()
        peak = status["memory_actual"]["peak_bytes"]
        data["peak_metal_bytes"] = peak
        persist()
        require(0 < peak <= 12 << 30, "Metal limit exceeded")

    ask = study.ask

    def request(client, body, row):
        text, parts = ask(client, dict(body, model=model), row)
        return text, merge_calls(parts)

    persist()
    try:
        identify(client, model)
        check()
        for kind in KINDS:
            case = dict(kind=kind, passed=False, calls=[])
            data["cases"].append(case)
            persist()
            try:
                with patch.object(study, "ask", request):
                    study.run_case(client, case, persist)
                validate_turns(
                    case,
                    fingerprint(
                        dict(payload(kind, *fixture(kind)), model=model)
                    ),
                )
                require(
                    case["calls"][0]["cached"] == 0,
                    "Unexpected initial prefix hit",
                )
            except Exception as exc:
                case.update(passed=False, error=str(exc)[:160])
            persist()
            check()
        screen_mac16_tools.evaluate(
            client, data["tools"], persist, model, guarded=False
        )
        check()
    except Exception as exc:
        data["error"] = str(exc)[:160]
        raise
    finally:
        persist()


def main():
    """Use a numeric loopback address, no proxy, no redirects and no user data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--quant", choices=("UD-IQ1_S", "UD-IQ2_S", "UD-IQ2_XXS"), required=True
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    model = "unsloth/Qwen4-35B-A3B-GGUF:" + args.quant
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=600
    ) as client:
        measure(client, model, args.output)


if __name__ == "__main__":
    sys.exit(main())
