"""Replay shadow selection with an explicit resource and return field."""

import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

import screen_mac16
import screen_mixed_tools as mixed
import screen_operation_choice as original
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import hardware, memory

STUDY = ROOT / "docs/performance/experiments/mac16-bound-operation"
REFERENCE = original.STUDY / "attempts/20261219T044526Z-29f8b2a2"
GENERIC = original.selection
IDENTIFIER = re.compile(r"(?<![\w-])[A-Za-z]+-[0-9]+(?![\w-])")
FIELD = re.compile(r"Returns only the (.+) for this resource\.")


def selection(body):
    """Extract a single literal ID from the request, never from a model answer."""
    payload = GENERIC(body)
    message = payload["messages"][-1]
    content = json.loads(message["content"])
    ids = IDENTIFIER.findall(content["request"])
    field = FIELD.fullmatch(content["output"])
    require(len(ids) == 1 and field is not None, "Ambiguous resource or output")
    content["output"] = dict(resource_id=ids[0], returned_field=field[1])
    message["content"] = json.dumps(content, ensure_ascii=False)
    return payload


def compare(rows, control):
    """Score the new decisions against immutable raw calls without resampling."""
    combined = []
    recovered, regressed = [], []
    for row, previous in zip(rows, control, strict=True):
        require(
            row["id"] == previous["id"]
            and set(row) == {"id", "selector", "choice"},
            "Changed pair",
        )
        combined.append(
            dict(previous, selector=row["selector"], choice=row["choice"])
        )
        target = "YES" if row["id"].endswith("/use") else "NO"
        if row["choice"] == target and previous["choice"] != target:
            recovered.append(row["id"])
        if row["choice"] != target and previous["choice"] == target:
            regressed.append(row["id"])
    with patch.object(original, "selection", selection):
        report = original.compare(combined)
    return dict(
        groups=report["groups"],
        selector_s=report["timing_s"]["selector"],
        recovered=recovered,
        regressed=regressed,
    )


def run(output):
    """Collect only new classifier replies on the same guarded model."""
    original.audit(REFERENCE)
    control = load(REFERENCE / "cases.json")
    host = hardware.identity()
    require(
        not output.exists()
        and host == control["host"]
        and memory.pressure() == 1,
        "Host or output",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        rows=[],
        pack_sha256=sha(ROOT / ".build/mixed/expert/evon-00001-of-00002.gguf"),
    )
    require(data["pack_sha256"] == control["pack_sha256"], "Changed pack")
    errors = 0
    try:
        with (
            patch.dict(
                os.environ, SCREEN_MAC16="iq1-compact", WEIGHT_ARM="expert"
            ),
            screen_mac16.server(
                mixed.__file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            for key, _, body in original.fixtures():
                result = original.observe(client, selection(body))
                row = dict(
                    id=key, selector=result, choice=original.decision(result)
                )
                data["rows"].append(row)
                save(output, data)
                print(key, row["choice"], flush=True)
                errors = errors + 1 if "error" in result else 0
                guard = (
                    client.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                require(
                    errors < 3
                    and memory.pressure() == 1
                    and not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == screen_mac16.LIMIT,
                    "Guard or transport failure",
                )
            data["report"] = compare(data["rows"], control["rows"])
    finally:
        save(output, data)


def audit(path):
    """Bind the two receipts to the same controls and check every decision."""
    original.audit(REFERENCE)
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-bound-operation-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    prior = load(REFERENCE / "receipt.json")["inputs_sha256"]
    require(
        all(inputs.get(k) == v for k, v in prior.items())
        and inputs["bound"] == sha(Path(__file__))
        and inputs["reference"] == sha(REFERENCE / "cases.json"),
        "Changed reference or implementation",
    )
    data = load(path / "cases.json")
    control = load(REFERENCE / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"] == control["host"]
        and data["simulated_ram"] is True
        and data["pack_sha256"] == inputs["pack"] == control["pack_sha256"]
        and data["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["slots"] == 1
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Changed engine or guard",
    )
    report = compare(data["rows"], control["rows"])
    require(report == data["report"], "Changed totals")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
