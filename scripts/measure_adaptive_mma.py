"""AX-03/09. Exercise automatic Metal selection on the pinned full IQ1 service."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import check_mma_match as match
import measure_guarded_mma as guarded
import measure_mma_stream as stream
from build_adaptive_mma import DESTINATION
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import config
from evoninfer.engine import metal_route


def worker():
    """Observe the normal provider selection. Never force a calibration vote."""
    calibrate = metal_route.calibrate

    def capture(*args, record=None, **kwargs):
        if record is None:
            record = {}
        choice = calibrate(*args, **kwargs, record=record)
        save(Path(os.environ["AX09_CAPTURE"]), dict(record, choice=choice))
        return choice

    with (
        patch.object(config, "paged_dir", lambda build: DESTINATION),
        patch.object(metal_route, "calibrate", capture),
    ):
        metal_route.register()
        return guarded.worker()


def run(path):
    """Reuse the unchanged frozen harness, grader, serial tool policy and primer."""
    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / "calibration.json"
        try:
            with (
                patch.dict(os.environ, AX09_CAPTURE=str(record)),
                patch.object(guarded, "__file__", __file__),
            ):
                stream.run(path, "guarded")
        finally:
            if path.exists() and record.exists():
                data = load(path)
                data["calibration"] = load(record)
                save(path, data)


def audit(path):
    """Keep comparisons to the guarded stream separate from the historic clock."""
    folder = path.parents[1]
    plan = read_plan(folder)
    status, digest = read_receipt(path, plan, sha(folder / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    hashes = receipt["inputs_sha256"]
    previous = ROOT / plan["inputs"]["comparison"]
    control = load(previous)
    baseline = load(previous.with_name("receipt.json"))
    require(
        status == "complete"
        and digest
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and plan["workload"] == "mac16-adaptive-replay-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_adaptive_mma.py",
            "{output}",
        ]
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["service_driver"] == sha(Path(__file__))
        and hashes["comparison"] == baseline["case_sha256"]
        and data["host"] == receipt["hardware"] == control["host"]
        and data["startup"]["id"] != control["startup"]["id"]
        and data["startup"]["active"] == control["startup"]["active"]
        and data["mapped_pack"] is True
        and data["pack_sha256"] == hashes["pack"]
        and not data.get("error")
        and 0 <= receipt["command_cpu"]["host_busy_fraction"] <= 0.6
        and all(
            receipt[k]["pressure"] == "Normal"
            for k in ("conditions_before", "conditions_after")
        ),
        "Unbound service or busy admission",
    )
    report = metal_route.grade(data["calibration"]["lines"], data["host"])
    choice = data["calibration"]["choice"]
    require(
        choice["rows"] == [1024, 2048]
        and all(v["enabled"] for v in report["widths"].values())
        and all(choice[k] == v for k, v in report.items())
        and data["metal_sha256"]
        == hashes["libggml-metal.so"]
        == choice["module"]
        and "EvonInfer IQ1 Metal matrix rows=2048" in data["dispatch"]
        and set(data["dispatch"])
        <= {
            "EvonInfer IQ1 Metal matrix rows=2048",
            "EvonInfer IQ1 Metal matrix rows=1024",
        },
        "Calibration or dispatch mismatch",
    )
    match.validate_primer(data)
    match.guarded.environment(data)
    match.grade_capture(data)
    speed = match.grade_execution(data, receipt)
    history = load(ROOT / plan["inputs"]["frozen_cases"])
    speed["matched_stream"] = match.wire(data) == match.wire(
        control
    ) and not any(match.trace_comparison(control, data).values())
    speed["historic_ratio"] = {
        c["kind"]: speed["cold"][c["kind"]]["first_s"] / c["calls"][0]["wall_s"]
        for c in history["cold"]
    }
    speed["repeat_pass"] = (
        speed["matched_stream"]
        and speed["warm_pass"]
        and max(speed["historic_ratio"].values()) <= 1.05
    )
    return speed


if __name__ == "__main__":
    guarded.FOLDER = DESTINATION
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
