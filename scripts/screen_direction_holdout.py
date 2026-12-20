"""Measure two frozen selectors on unseen directional and state contrasts."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import screen_bound_operation as bound
import screen_mac16
import screen_mixed_tools as mixed
import screen_operation_choice as original
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import hardware, memory

STUDY = ROOT / "docs/performance/experiments/mac16-direction-holdout"
CASES = STUDY / "operations.json"
ARMS = {"generic": bound.GENERIC, "bound": bound.selection}


def disjoint(operations, previous):
    """Retain distinct IDs, capabilities and prompts across both cohorts."""

    def parts(op):
        return [
            op["name"],
            op["id"],
            op["output"],
            *(
                op[lang][kind]
                for lang in ("en", "zh")
                for kind in ("use", "skip")
            ),
        ]

    seen = {part for op in previous for part in parts(op)}
    require(len(operations) == 10, "Incomplete holdout")
    for op in operations:
        for part in parts(op):
            require(part and part not in seen, "Reused item")
            seen.add(part)


def fixtures():
    """Alternate which selector runs first for each language and intent."""
    disjoint(load(CASES), load(original.CASES))
    with patch.object(original, "CASES", CASES):
        items = list(original.fixtures())
    for index, (key, expected, body) in enumerate(items):
        first = (
            index // 4 + int(expected is not None) + int(key.startswith("zh/"))
        ) % 2
        yield key, expected, body, tuple(ARMS)[:: 1 - 2 * first]


def compare(rows):
    """Share one unmodified raw observation across the two independent arms."""
    paired = {arm: [] for arm in ARMS}
    recovered, regressed = [], []
    for row, (key, expected, _, order) in zip(rows, fixtures(), strict=True):
        require(
            row["id"] == key and row["order"] == [*order, "raw"],
            "Changed case or order",
        )
        target = "YES" if expected is not None else "NO"
        for arm in ARMS:
            paired[arm].append(
                dict(
                    id=key,
                    selector=row[arm],
                    choice=original.decision(row[arm]),
                    raw=row["raw"],
                    reason=row["reason"],
                )
            )
        before, after = (paired[arm][-1]["choice"] == target for arm in ARMS)
        if before != after:
            (recovered if after else regressed).append(key)
    reports = {}
    for arm, selector in ARMS.items():
        with (
            patch.object(original, "CASES", CASES),
            patch.object(original, "selection", selector),
        ):
            reports[arm] = original.compare(paired[arm])
    raw = reports["generic"]["timing_s"].pop("raw")
    require(
        reports["bound"]["timing_s"].pop("raw") == raw, "Different raw calls"
    )
    return dict(
        arms=reports, raw_s=raw, recovered=recovered, regressed=regressed
    )


def run(output):
    """Collect each arm once, then one raw response regardless of the decisions."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1,
        "Host or output",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        rows=[],
        pack_sha256=sha(ROOT / ".build/mixed/expert/evon-00001-of-00002.gguf"),
    )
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
            for key, expected, body, order in fixtures():
                row = dict(id=key, order=[])
                data["rows"].append(row)
                for stage in (*order, "raw"):
                    payload = body if stage == "raw" else ARMS[stage](body)
                    row[stage] = original.observe(client, payload)
                    row["order"].append(stage)
                    save(output, data)
                    errors = errors + 1 if "error" in row[stage] else 0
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
                row["reason"] = original.single.grade(row["raw"], expected)
                print(
                    key,
                    *(original.decision(row[arm]) for arm in ARMS),
                    row["reason"],
                    flush=True,
                )
                save(output, data)
            data["report"] = compare(data["rows"])
    finally:
        save(output, data)


def audit(path):
    """Check the frozen selectors, guard and both complete sets of decisions."""
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-direction-holdout-v1",
        "Incomplete trial",
    )
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    prior = load(ROOT / plan["inputs"]["control_receipt"])["inputs_sha256"]
    require(
        all(inputs.get(k) == v for k, v in prior.items() if k != "reference"),
        "Changed control",
    )
    for key in (
        "control_receipt",
        "holdout",
        "directions",
        "selector",
        "bound",
        "operations",
        "selection",
        "negative_runner",
        "guidance",
        "gate",
        "grader",
    ):
        require(
            inputs[key] == sha(ROOT / plan["inputs"][key]), "Changed inputs"
        )
    data = load(path / "cases.json")
    active, guard = data["startup"]["active"], data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["host"]["chip"] == "Apple M2 Max"
        and data["host"]["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True
        and data["pack_sha256"]
        == inputs["pack"]
        == load(STUDY.parent / "mac16-mixed-expert/recipe.json")["sha256"]
        and inputs["base2"] == inputs["ngram"]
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
    report = compare(data["rows"])
    require(report == data["report"], "Changed totals")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
