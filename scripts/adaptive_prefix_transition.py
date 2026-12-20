"""AX-08/09. Verify real disk restores across injected launch-pressure changes."""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import guarded_reader_exit as exit_probe
import measure_adaptive_mma as adaptive
import measure_guarded_mma as guarded
import measure_short_admission as admission
import perf_cores
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import config, hardware, memory
from evoninfer.engine import metal_route as route

# The first two launches write separate entries. The next two must restore
# only their own entry. The last owner must miss despite an identical prompt.
LEVELS = (1, 2, 1, None, 1)


def fixture(index):
    """Keep the pre-user context fixed. Never offer a callable tool."""
    system = "Reference colors:" + " red blue green yellow" * 620
    system += "\nCopy the ticket from the user to the ticket field exactly."
    ticket = f"CI-{5821 + index * 3}"
    schema = dict(
        type="object",
        properties={"ticket": {"type": "string"}},
        required=["ticket"],
        additionalProperties=False,
    )
    return dict(
        model=config.MODEL,
        temperature=0,
        stream=False,
        reasoning_effort="off",
        max_tokens=64,
        prompt_cache_key="transition-v2",
        user="workspace-b" if index == 4 else "workspace-a",
        messages=[
            dict(role="system", content=system),
            dict(role="user", content="Ticket: " + ticket),
        ],
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="ticket", strict=True, schema=schema),
        ),
    ), dict(ticket=ticket)


def worker():
    """Inject only at command construction. Keep the real admission guard live."""
    folder = Path(os.environ["AX08_TRANSITION"])
    configure = route.CalibratedReader.configure
    launches = []

    def observe(reader, argv):
        level = load(folder / "level.json")["pressure"]
        require(memory.pressure() == 1, "Actual system pressure")
        with patch.object(
            route, "memory", SimpleNamespace(pressure=lambda: level)
        ):
            command = configure(reader, argv)
        launches.append(dict(pressure=level, mask=command[2], gpu=command[1]))
        save(folder / "launches.json", launches)
        return command

    with patch.object(route.CalibratedReader, "configure", observe):
        return adaptive.worker()


def run(path):
    """Use one isolated API and normal idle unload between all five calls."""
    host = hardware.identity()
    require(
        not path.exists()
        and memory.pressure() == 1
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30),
        "Unexpected host or pressure",
    )
    data = dict(host=host, simulated_ram=True, rows=[], admission=[])
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        save(folder / "level.json", dict(pressure=1))
        try:
            guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
            guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
            with patch.object(admission, "perf_host", perf_cores):
                admission.admit(data["admission"])
            with (
                patch.dict(
                    os.environ,
                    AX08_TRANSITION=tmp,
                    AX09_CAPTURE=str(folder / "calibration.json"),
                    SCREEN_MAC16="iq1-compact",
                ),
                guarded.warm.study.screen_mac16.server(
                    __file__, 16, False, data, expected_draft=False
                ) as client,
            ):
                data["initial"] = exit_probe.inspect(client, data)
                for i, level in enumerate(LEVELS):
                    require(memory.pressure() == 1, "Pressure before request")
                    body, _ = fixture(i)
                    row = dict(index=i, input_sha256=fingerprint(body))
                    data["rows"].append(row)
                    if i:
                        row["unload"] = (
                            client.post("/nano/unload")
                            .raise_for_status()
                            .json()
                        )
                        require(
                            row["unload"] == {"unloaded": True},
                            "Idle unload failed",
                        )
                        save(folder / "level.json", dict(pressure=level))
                    response = client.post(
                        "/v1/chat/completions", json=body, timeout=150
                    )
                    row.update(
                        status=response.status_code,
                        wire=response.content.decode("utf-8"),
                    )
                    row["after"] = exit_probe.inspect(client, data)
                    info = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()
                    )
                    row["prefix"] = info["agent_prefix"]
                    row["mask"] = info["engine_profile"]["metal_launch_rows"]
                    row["module"] = guarded.warm.verify(guarded.FOLDER, 2048)
                    save(path, data)
                    print(
                        i, row["status"], row["mask"], row["prefix"], flush=True
                    )
                    require(
                        response.status_code < 500 and row["after"]["live"],
                        "Worker failed",
                    )
        finally:
            for name in ("calibration", "launches"):
                if (folder / (name + ".json")).is_file():
                    data[name] = load(folder / (name + ".json"))
            save(path, data)


def grade(data):
    """Reject a cross-mask read, hidden restart, stale operand or partial completion."""
    initial = data["initial"]
    require(
        initial["live"] is True
        and initial["starts"] == 1
        and initial["failures"] == 0,
        "Initial worker",
    )
    peak = 0
    for info in [initial] + [row["after"] for row in data["rows"]]:
        guard = info["guard"]
        require(
            guard["blocked"] is False
            and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
            "Memory guard",
        )
        peak = max(peak, guard["peak_bytes"])
    hits = []
    for i, (level, row, launch) in enumerate(
        zip(LEVELS, data["rows"], data["launches"], strict=True)
    ):
        mask = [1024, 2048] if level == 1 else []
        body, expected = fixture(i)
        after = row["after"]
        require(
            row["index"] == i
            and row["input_sha256"] == fingerprint(body)
            and row["status"] == 200
            and row.get("unload") == ({"unloaded": True} if i else None)
            and after["live"] is True
            and after["starts"] == i + 1
            and after["failures"] == 0
            and launch
            == dict(
                pressure=level,
                gpu="EVON_MMA_GPU=" + data["host"]["chip"],
                mask="EVON_MMA_ROWS=" + ",".join(map(str, mask)),
            )
            and row["mask"] == mask,
            "Launch identity",
        )
        wire = json.loads(row["wire"])
        (choice,) = wire["choices"]
        require(
            choice["finish_reason"] == "stop"
            and not choice["message"].get("tool_calls")
            and json.loads(choice["message"]["content"]) == expected,
            "Wrong receipt",
        )
        hits.append(wire["usage"]["prompt_tokens_details"]["cached_tokens"])
        prefix = row["prefix"]
        require(
            prefix["enabled"] is True
            and prefix["failures"] == 0
            and prefix["writes"] == [1, 2, 2, 2, 3][i]
            and prefix["reads"] == [0, 0, 1, 2, 2][i]
            and (hits[-1] >= 512 if i in (2, 3) else hits[-1] == 0),
            "Cross-mask or missing restore",
        )
    return dict(
        typed_answers=5,
        launches=5,
        fresh_writes=3,
        disk_restores=2,
        cached_tokens=hits,
        peak_bytes=peak,
        simulated_pressure=True,
        product_qualified=False,
    )


def audit(path):
    """Bind both launches and all recorded replies to the new reader identity."""
    folder = path.parents[1]
    plan = read_plan(folder)
    status, digest = read_receipt(path, plan, sha(folder / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    hashes = receipt["inputs_sha256"]
    control = load(ROOT / plan["inputs"]["admitted_service"])
    vote = data["calibration"]["choice"]
    report = route.grade(data["calibration"]["lines"], data["host"])
    require(
        status == "complete"
        and digest
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and plan["workload"] == "adaptive-iq1-prefix-transition-v2"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/adaptive_prefix_transition.py",
            "{output}",
        ]
        and hashes["transition"] == sha(Path(__file__))
        and hashes["route"] == sha(Path(route.__file__))
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["pack"] == guarded.pack.EXPERT[1]
        and hashes["ngram"] == guarded.pack.NGRAM[1]
        and len(data["admission"]) == admission.SAMPLES
        and all(
            admission.allowed(s, admission.SECONDS) for s in data["admission"]
        )
        and data["host"] == receipt["hardware"] == control["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["active"] == control["startup"]["active"]
        and data["startup"]["id"] != control["startup"]["id"]
        and vote["rows"] == [1024, 2048]
        and all(v["enabled"] for v in report["widths"].values())
        and all(vote[k] == v for k, v in report.items())
        and vote["module"]
        == hashes["libggml-metal.so"]
        == control["metal_sha256"]
        and all(row["module"] == vote["module"] for row in data["rows"]),
        "Unbound transition evidence",
    )
    return grade(data)


if __name__ == "__main__":
    guarded.FOLDER = adaptive.DESTINATION
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
