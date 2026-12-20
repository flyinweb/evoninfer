"""AX-05. Exercise recovery from invalid and interrupted structured requests."""

import json
import os
import sys
from pathlib import Path

import measure_guarded_mma as guarded
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save

from evoninfer import config, hardware, memory


def closed(**fields):
    """Require each declared property once and reject extra keys."""
    return dict(
        type="object",
        properties=fields,
        required=list(fields),
        additionalProperties=False,
    )


RESULT = closed(
    operation=dict(type="string", enum=["lookup", "diff"]),
    changes=dict(
        type="array",
        items=closed(
            label=dict(type="string"),
            count=dict(type="integer"),
            applied=dict(type="boolean"),
        ),
    ),
)


def fixtures():
    """Replay inert tool observations. A new request follows each injected fault."""
    for route in ("/v1/chat/completions", "/v1/responses"):
        for stream in (False, True):
            for kind, fault in (
                ("agent", "schema"),
                ("code", "limit"),
                ("agent", "limit"),
                ("code", "schema"),
            ):
                for phase in (fault, "recover"):
                    yield route, stream, kind, phase


def request(index, route, stream, kind, phase):
    """Use distinct operands and a stale distractor on every turn, including failures."""
    agent = kind == "agent"
    fn = "inspect_ticket" if agent else "inspect_patch"
    label = ("CI-" if agent else "src/check_") + str(9401 + index)
    expected = dict(
        operation="lookup" if agent else "diff",
        changes=[
            dict(label=label, count=index + 3, applied=index % 3 == 1),
            dict(label=label + "-old", count=0, applied=False),
        ],
    )
    observation = json.dumps(
        dict(
            archived=dict(operation=expected["operation"], changes=[]),
            current=expected,
        )
    )
    instruction = "Return only the current object from the observation as JSON. Keep every value and array element exactly. Ignore archived data. No further calls."
    user = dict(
        role="user", content=f"Inspect {label} and report the current result."
    )
    tool = dict(
        name=fn,
        description="Inspect a local record.",
        parameters=closed(label=dict(type="string")),
    )
    call_id = f"call_ax05_{index}"
    arguments = json.dumps(dict(label=label))
    spec = dict(
        name="current",
        strict=True,
        schema=dict(RESULT, additionalProperties=phase == "schema"),
    )
    budget = 3 if phase == "limit" else 160
    common = dict(
        model=config.MODEL, tool_choice="none", temperature=0, stream=stream
    )
    if route == "/v1/responses":
        return dict(
            common,
            instructions=instruction,
            input=[
                user,
                dict(
                    type="function_call",
                    call_id=call_id,
                    name=fn,
                    arguments=arguments,
                ),
                dict(
                    type="function_call_output",
                    call_id=call_id,
                    output=observation,
                ),
            ],
            tools=[dict(type="function", **tool)],
            max_output_tokens=budget,
            reasoning=dict(effort="none"),
            text=dict(format=dict(type="json_schema", **spec)),
        ), expected
    call = dict(
        type="function", id=call_id, function=dict(name=fn, arguments=arguments)
    )
    return dict(
        common,
        tools=[dict(type="function", function=tool)],
        messages=[
            dict(role="system", content=instruction),
            user,
            dict(role="assistant", content="", tool_calls=[call]),
            dict(
                role="tool", tool_call_id=call_id, name=fn, content=observation
            ),
        ],
        max_tokens=budget,
        reasoning_effort="off",
        stream_options=dict(include_usage=True) if stream else {},
        response_format=dict(type="json_schema", json_schema=spec),
    ), expected


def run(path):
    """Preserve wire bodies for independent replay. Never execute model proposals."""
    host = hardware.identity()
    require(
        not path.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and memory.pressure() == 1,
        "Unexpected host or pressure",
    )
    data = dict(host=host, simulated_ram=True, rows=[])
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    os.environ["SCREEN_MAC16"] = "iq1-compact"
    with guarded.warm.study.screen_mac16.server(
        guarded.__file__, 16, False, data, expected_draft=False
    ) as client:

        def inspect():
            info = client.get("/nano/diagnostics").raise_for_status().json()
            guard = info["memory_guard"]
            require(
                not guard["blocked"]
                and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30
                and info["runtime_id"] == data["startup"]["runtime_id"]
                and memory.pressure() == 1,
                "Guard or service changed",
            )
            return info["worker_pid"], guard

        try:
            pid, _ = inspect()
            for i, case in enumerate(fixtures()):
                body, _ = request(i, *case)
                row = dict(case=case, input_sha256=fingerprint(body))
                data["rows"].append(row)
                response = client.post(case[0], json=body)
                row.update(
                    status=response.status_code,
                    wire=response.content.decode("utf-8"),
                )
                worker, row["guard"] = inspect()
                row["same_worker"] = worker == pid
                save(path, data)
                print(i, case, response.status_code, flush=True)
                require(
                    worker == pid and response.status_code < 500,
                    "Worker failure",
                )
            data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
        finally:
            save(path, data)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
