"""AX-03/09. Repeated independent crossovers using the staged Mac reader helper."""

import json
import sys
from pathlib import Path

from build_adaptive_mma import DESTINATION
from check_agent_32k import require
from perf_journal import (
    ROOT,
    audited_source,
    load,
    read_plan,
    read_receipt,
    save,
    sha,
)

from evoninfer import hardware, memory
from evoninfer import paged_model as pm
from evoninfer.engine import metal_route as route


def run(path):
    """Keep every local preflight, including an empty mask or a failed command."""
    host = hardware.identity()
    require(
        not path.exists()
        and host["ram_bytes"] >= 16 << 30
        and memory.pressure() == 1,
        "Admission",
    )
    reader = pm.reader(
        host,
        12 << 30,
        pm.VARIANT,
        sparse=True,
        cpu=False,
        prompt_batch=None,
        recirculation=False,
        prefill=pm.COLD_MODE,
    )
    data = dict(host=host, attempts=[])
    save(path, data)
    for i in range(3):
        require(memory.pressure() == 1, "Pressure")
        row = {}
        data["attempts"].append(row)
        try:
            row["choice"] = route.calibrate(
                DESTINATION, host, 12 << 30, reader, record=row
            )
            row["pressure"] = memory.pressure()
            print(i, row["choice"]["reason"], row["choice"]["rows"], flush=True)
            require(
                "device" in row["choice"] and row["pressure"] == 1,
                "Probe failed",
            )
        finally:
            save(path, data)


def audit(path):
    """Require every numerical grid and every mirrored pair on the same real device."""
    folder = path.parents[1]
    plan = read_plan(folder)
    status, digest = read_receipt(path, plan, sha(folder / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    require(
        status == "complete"
        and digest
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and data["host"] == receipt["hardware"]
        and len(data["attempts"]) == 3
        and plan["workload"] == "mac-adaptive-mma-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/qualify_adaptive_mma.py",
            "{output}",
        ]
        and hashes["qualification"]
        == audited_source(plan, "qualification", __file__)
        and hashes["route"] == audited_source(plan, "route", route.__file__)
        and hashes["source"] == route.SHADER
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        ),
        "Unbound probe",
    )
    votes = []
    for row in data["attempts"]:
        report = route.grade(row["lines"], data["host"])
        choice = row["choice"]
        widths = [
            n for n in (1024, 2048) if report["widths"][str(n)]["enabled"]
        ]
        require(
            row["pressure"] == 1
            and choice["rows"] == widths
            and choice["module"] == hashes["libggml-metal.so"]
            and report["device"]["ram"] == data["host"]["ram_bytes"]
            and all(choice[k] == v for k, v in report.items()),
            "Mismatched route",
        )
        votes.append(widths)
    return dict(
        votes=votes,
        stable=all(x == [1024, 2048] for x in votes),
        product_qualified=False,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
