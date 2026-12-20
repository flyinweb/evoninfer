"""AX-03. Compare KV replica counts under a mirrored, constant-output schedule."""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import check_mma_oracle as oracle
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

PROBE = ROOT / "tests/metal/mma_locality.swift"
PRIOR = ROOT / (
    "docs/performance/experiments/mac16-mma-oracle/"
    "attempts/20261219T211216Z-d3a0f823/cases.json"
)


def schedule():
    """Two warmups, then a complete reversal of all 24 dispatches."""
    yield 0, 0, 0, 2
    yield 0, 0, 1, 13
    for iteration in (1, 2):
        for step in range(12):
            pos = step if iteration == 1 else 11 - step
            for arm in (0, 1) if iteration == 1 else (1, 0):
                yield iteration, pos, arm, 2 if arm == 0 else pos + 2


def windows(values):
    """Use logical position even in the reverse pass."""
    early = statistics.median(values[:4])
    late = statistics.median(values[-4:])
    return dict(early=early, late=late, ratio=late / early)


def grade(lines):
    """Retain rejected orders and check the output contract before timing."""
    samples = {}
    for line, expected in zip(lines, schedule(), strict=True):
        fields = line.split()
        i, pos, arm, replicas = expected
        require(
            len(fields) == 10
            and tuple(map(int, fields[:4])) == expected
            and int(fields[4]) == replicas * 2051
            and fields[6:9] == ["true"] * 3
            and int(fields[9]) in (0, 1),
            "Unexpected order, address count, output, guard or thermal state",
        )
        ms = float(fields[5])
        require(math.isfinite(ms) and ms > 0, "Invalid Metal interval")
        samples[i, pos, arm] = ms
    result = []
    for i in (1, 2):
        fixed = [samples[i, pos, 0] for pos in range(12)]
        growing = [samples[i, pos, 1] for pos in range(12)]
        ratios = [g / f for g, f in zip(growing, fixed, strict=True)]
        result.append(
            dict(
                fixed_ms=windows(fixed),
                growing_ms=windows(growing),
                paired_ratio=windows(ratios),
            )
        )
    return result


def audit(path):
    """Recompute both contrasts and the independent admission conditions."""
    study = path.parents[1]
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    inputs = receipt["inputs_sha256"]
    with patch.object(oracle, "PROBE", PROBE):
        program = hashlib.sha256(oracle.swift().encode()).hexdigest()
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-mma-locality-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/check_mma_locality.py",
            "{output}",
        ]
        and data["program"] == program
        and data["candidate"] == load(PRIOR)["candidate"]
        and data["host"] == receipt["hardware"]
        and data["host"]["chip"] == "Apple M2 Max"
        and data["host"]["gpu_cores"] == 38
        and data["phase"] == "probe"
        and data["returncode"] == 0
        and inputs["source"] == oracle.SHADER
        and inputs["archive"] == oracle.SOURCE_SHA256
        and inputs["driver"] == sha(Path(__file__))
        and inputs["locality"] == sha(PROBE)
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in inputs.items()
            if k != "archive"
        ),
        "Unbound locality probe",
    )
    passes = grade(data["lines"])
    require(passes == data["report"], "Changed contrast")
    cpu = receipt["command_cpu"]["host_busy_fraction"]
    admitted = (
        0 <= cpu < 0.60
        and data["pressure"] == 1
        and all(
            receipt[k]["pressure"] == "Normal"
            for k in ("conditions_before", "conditions_after")
        )
        and all(0.90 <= p["fixed_ms"]["ratio"] <= 1.10 for p in passes)
    )
    return dict(
        passes=passes,
        host_busy_fraction=cpu,
        admitted=admitted,
        footprint_signal=admitted
        and all(p["paired_ratio"]["ratio"] >= 1.05 for p in passes),
        product_qualified=False,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2, allow_nan=False))
    else:
        # Reuse the pinned archive, ABI, compiler and timeout handling unchanged.
        with (
            patch.object(oracle, "PROBE", PROBE),
            patch.object(oracle, "grade", grade),
        ):
            oracle.run(Path(sys.argv[1]))
