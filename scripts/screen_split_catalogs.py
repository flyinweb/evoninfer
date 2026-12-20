"""AX-01/05 inert first-proposal diagnostic. No answer labels enter generation."""

import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import measure_mac_tools as tools
import screen_mac16 as lab
import screen_tool_abstention as negative
import split_tool_protocol as protocol
import tool_accuracy as gate
import tool_qualification as policy
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save, sha

from evoninfer import hardware, memory, structured


def negatives():
    """Use a disjoint offset from the original stride-zero and stride-four samples."""
    path = tools.ROOT / negative.FILE
    require(sha(path) == negative.DIGEST, "Negative input changed")
    rows = tools.read_rows(path)
    require(len(rows) == 240, "Wrong negative cohort")
    for index in range(3, 240, 8):
        item = rows[index]
        require(item["id"] == f"irrelevance_{index}", "Wrong negative ID")
        (fn,) = item["function"]
        function = dict(
            fn,
            name=fn["name"].replace(".", "_"),
            parameters=tools.schema(fn["parameters"], tools.TYPES),
        )
        yield (
            item["id"],
            dict(
                model=tools.config.MODEL,
                messages=item["question"][0],
                tools=tools.tools_for([function]),
                user="demo",
                stream=True,
                temperature=0,
                reasoning_effort="off",
                max_tokens=160,
            ),
        )


def ask(client, body, call):
    """Capture the complete native message and finish. No retries on transport errors."""
    call.update(
        input_sha256=fingerprint(body),
        mode=body["response_format"]["type"],
        budget=body["max_tokens"],
    )
    start = time.perf_counter()
    try:
        response = client.post("/v1/chat/completions", json=body)
        data = response.json()
        if response.status_code != 200:
            call.update(
                error=data.get("error", {}).get("code") or "api_error",
                status=response.status_code,
            )
            return
        (choice,) = data["choices"]
        call.update(
            message=choice["message"],
            finish=choice["finish_reason"],
            usage=data["usage"],
        )
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        call.update(error=type(exc).__name__)
    finally:
        call["seconds"] = time.perf_counter() - start


def evaluate(body, submit):
    """A pure replayable state machine. Never choose by the desired answer."""
    row = dict(finish="stop", tool_calls=[], calls=[])
    request = protocol.selector(body)
    for step in ("selection", "arguments"):
        call = dict(step=step)
        row["calls"].append(call)
        submit(request, call)
        if "error" in call:
            return dict(row, error=call["error"], failure="request")
        if call["finish"] == "length":
            return dict(row, finish="length", failure="truncated")
        try:
            structured.verify(
                call["message"], call["finish"], structured.schema(request)
            )
            text = call["message"]["content"]
            if step == "selection":
                decision = json.loads(text)
                row["operation"] = decision["operation"]
                budget = body["max_tokens"] - call["usage"]["completion_tokens"]
                request = protocol.arguments(body, decision, budget)
                if request is None:
                    return dict(row, abstained=True)
            else:
                action = protocol.proposal(body, decision, text)
                return dict(row, finish="tool_calls", tool_calls=[action])
        except (ValueError, TypeError, KeyError) as exc:
            return dict(row, failure=step, detail=str(exc)[:120])
    raise RuntimeError("Missing terminal decision")


def run(output):
    """Execute one isolated worker and two disjoint cohorts under the same policy."""
    host = hardware.identity()
    require(
        not output.exists()
        and memory.pressure() == 1
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30),
        "Host, pressure or output",
    )
    expected = gate.cohort()
    data = dict(host=host, simulated_ram=True, tools=[], negatives=[])
    save(output, data)
    try:
        with (
            patch.dict(os.environ, SCREEN_MAC16="iq1-compact"),
            lab.server(
                __file__, 16, False, data, expected_draft=False
            ) as client,
        ):

            def check():
                info = client.get("/nano/diagnostics").raise_for_status().json()
                guard = data["guard"] = info["memory_guard"]
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == 12 << 30
                    and memory.pressure() == 1,
                    "Guard or pressure",
                )
                require(
                    info["worker_pid"]
                    == data.setdefault("pid", info["worker_pid"]),
                    "Worker changed",
                )

            check()
            errors = 0
            for label, inputs in (
                ("negatives", list(negatives())),
                ("tools", [(k, b) for k, b, _ in expected]),
            ):
                for key, body in inputs:
                    row = evaluate(body, lambda req, c: ask(client, req, c))
                    row.update(id=key, fixture_sha256=fingerprint(body))
                    data[label].append(row)
                    errors = errors + 1 if "error" in row else 0
                    check()
                    if len(data[label]) % 10 == 0 or errors:
                        save(output, data)
                        print(
                            label,
                            len(data[label]),
                            row.get("error"),
                            data["guard"]["peak_bytes"],
                            flush=True,
                        )
                    require(errors < 3, "Three consecutive API errors")
            for row, (_, _, answer) in zip(
                data["tools"], expected, strict=True
            ):
                row["reason"] = gate.verdict(row, answer)
            data["score"] = policy.score(data["tools"], expected)
            print(data["score"], flush=True)
    finally:
        data.pop("pid", None)
        save(output, data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(lab.worker())
    run(Path(sys.argv[1]))
