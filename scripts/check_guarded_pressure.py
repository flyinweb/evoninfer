"""AX-09/05. Verify cold concurrency, rejection before inference and exact recovery."""

import json
import sys
from pathlib import Path

import check_guarded_recovery as recovery
import guarded_pressure as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def denied(row, status, code):
    """A failed admission must not start a stream or surface a model answer."""
    obj = json.loads(row["wire"])
    require(
        row["status"] == status
        and set(obj) == {"error"}
        and obj["error"]["code"] == code
        and obj["error"]["type"]
        == ("rate_limit_error" if status == 429 else "server_error")
        and (status != 429 or row["retry_after"] == "1"),
        "Bad admission response",
    )


def grade(data):
    """Replay raw client, watcher and gate evidence, independent of row ordering."""
    rows = data["requests"]
    require(set(rows) == {str(i) for i in range(20)}, "Missing requests")
    stages = ("initial", "unloaded", "denied", "restored")
    peak = 0
    for stage, starts, live in zip(
        stages, (1, 1, 1, 2), (True, False, False, True), strict=True
    ):
        info = data[stage]
        guard = info["guard"]
        require(
            info["live"] is live
            and info["starts"] == starts
            and info["failures"] == 0
            and guard["blocked"] is False
            and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
            "Reader or memory state",
        )
        peak = max(peak, guard["peak_bytes"])
    require(
        data["unloaded"]["guard"]["last_unload"] == "system_pressure",
        "Missing idle unload",
    )
    check = data["denied"]["guard"]["last_budget_check"]
    require(
        check["phase"] == "cold"
        and check["startup_bytes"] > 12 << 30
        and check["measured_bytes"] > 0,
        "Missing cold reservation",
    )
    events = data["events"]
    released = [e for e in events if e["event"] == "release"]
    require(
        len(released) == 19
        and released[-1]["outstanding"] == 0
        and all(
            e["admission_capacity"] == e["admission_peak"] == 16
            and e["admission_rejected"] == 1
            for e in released
        ),
        "Permit leak or duplicate admission",
    )
    active = [e for e in events if e["event"] != "release"]
    require(
        active
        == [
            dict(event="execute", starts=1),
            dict(event="entered", pending=1),
            dict(
                event="full",
                pending=16,
                admission_peak=16,
                admission_capacity=16,
                admission_rejected=0,
            ),
            dict(event="resume", pressure=4, pending=16),
            dict(event="cold", pending=2, starts=1),
            dict(event="execute", starts=2),
            dict(event="execute", starts=2),
        ],
        "Wrong execution count, queue depth or pressure sequence",
    )
    for index in range(20):
        row = rows[str(index)]
        case, body, expected = study.fixture(index)
        require(row["input_sha256"] == fingerprint(body), "Mismatched request")
        if 1 <= index <= 15:
            denied(row, 503, "memory_pressure")
        elif index == 16:
            denied(row, 429, "queue_full")
        elif index == 17:
            denied(row, 503, "memory_budget")
        else:
            recovery.grade(row, case, expected)
    return dict(
        queued_pressure_rejections=15,
        queue_full=1,
        cold_budget_rejections=1,
        executions=3,
        exact_receipts=3,
        permits_released=len(released),
        reader_starts=data["restored"]["starts"],
        peak_bytes=peak,
        pressure_simulated=True,
        product_qualified=False,
    )


def audit(path):
    """Require the previously matched guarded build and both measured Metal modules."""
    directory = path.parents[1]
    plan = read_plan(directory)
    status, digest = read_receipt(path, plan, sha(directory / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    previous = load(ROOT / plan["inputs"]["service_receipt"])
    matched = load(ROOT / plan["inputs"]["service_cases"])
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-guarded-pressure-v1"
        and plan["command"]
        == [".venv/bin/python", "-u", "scripts/guarded_pressure.py", "{output}"]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and previous["status"] == "complete"
        and previous["case_sha256"] == hashes["service_cases"]
        and all(hashes[k] == v for k, v in previous["inputs_sha256"].items())
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["pressure_driver"] == sha(Path(study.__file__))
        and hashes["libggml-metal.so"]
        == data["metal_sha256"]
        == data["restored_metal_sha256"]
        and hashes["native_scheduler"] == data["scheduler"]
        and hashes["pack"] == study.guarded.pack.EXPERT[1]
        and hashes["ngram"] == study.guarded.pack.NGRAM[1]
        and data["host"] == receipt["hardware"] == matched["host"]
        and data["simulated_ram"] is True
        and data["simulated_pressure"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != matched["startup"]["id"]
        and data["startup"]["active"] == matched["startup"]["active"],
        "Unmatched guarded service",
    )
    return grade(data)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
