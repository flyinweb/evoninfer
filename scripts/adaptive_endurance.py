"""AX-05/08/09/15. Alternate long prefill and isolated typed API work in one process."""

import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import check_guarded_recovery as grader
import guarded_recovery as recovery
import measure_adaptive_mma as adaptive
import measure_guarded_mma as guarded
import measure_short_admission as admission
import perf_cores
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import hardware, memory

EPOCHS = 8
GIB = 1 << 30


def schedule():
    """Keep each negative adjacent to its recovery. Cross endpoints between blocks."""
    cases = list(recovery.fixtures())
    for epoch in range(EPOCHS + 1):
        if epoch in (0, 4, 8):
            yield (
                epoch,
                None,
                dict(guarded.warm.primer(), user=f"soak-{epoch}"),
                "READY",
            )
        if epoch == EPOCHS:
            break
        for i in range(len(cases)):
            case = cases[(i + epoch * 10) % len(cases)]
            body, expected = recovery.request(
                700 + epoch * len(cases) + i, *case
            )
            yield epoch, case, body, expected


def inspect(client, data, pid):
    """Read only the anonymous guard and compare process identity locally."""
    info = client.get("/nano/diagnostics").raise_for_status().json()
    current = info["worker_pid"]
    guard = info["memory_guard"]
    row = dict(
        same_worker=bool(current and (pid is None or pid == current)),
        same_runtime=info["runtime_id"] == data["startup"]["runtime_id"],
        starts=info["worker_starts"],
        pressure=memory.pressure(),
        peak=guard["peak_bytes"],
        accounted=guard["accounted_bytes"],
        limit=guard["limit_bytes"],
        blocked=guard["blocked"],
    )
    return current, row


def healthy(row):
    """Reject any worker replacement or pressure signal before continuing."""
    require(
        row["same_worker"] is True
        and row["same_runtime"] is True
        and row["starts"] == 1
        and row["blocked"] is False
        and row["pressure"] == 1
        and 0 < row["accounted"] <= row["peak"] <= row["limit"] == 12 * GIB,
        "Reader changed or resource limit reached",
    )


def exercise(client, data, path):
    """Run every request once with live process and pressure checks."""
    pid, data["initial"] = inspect(client, data, None)
    healthy(data["initial"])
    data["module"] = guarded.warm.verify(adaptive.DESTINATION, 2048)
    started = time.monotonic()
    for index, (epoch, case, body, _) in enumerate(schedule()):
        if epoch == len(data["headroom"]):
            checks = []
            data["headroom"].append(checks)
            admission.admit(checks)
        require(memory.pressure() == 1, "Pressure before call")
        row = dict(epoch=epoch, case=case, input_sha256=fingerprint(body))
        data["rows"].append(row)
        if case is None:
            text, parts = guarded.warm.study.study.ask(client, body, row)
            row.update(text=text, parts=parts)
        else:
            response = client.post(case[0], json=body)
            row.update(
                status=response.status_code, wire=response.content.decode()
            )
        _, row["health"] = inspect(client, data, pid)
        row["elapsed_s"] = time.monotonic() - started
        save(path, data)
        healthy(row["health"])
        require(row.get("status", 200) < 500, "Server error")
        if not case or index % 16 == 0:
            print(index, epoch, row["health"]["peak"], flush=True)
    data["final_module"] = guarded.warm.verify(adaptive.DESTINATION, 2048)


def run(path):
    """Exercise a disposable loopback worker with no permissions to call tools."""
    host = hardware.identity()
    require(
        not path.exists()
        and memory.pressure() == 1
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 * GIB),
        "Host",
    )
    data = dict(
        host=host, simulated_ram=True, rows=[], headroom=[], admission=[]
    )
    save(path, data)
    original = subprocess.Popen
    with (
        tempfile.TemporaryDirectory() as temp,
        tempfile.TemporaryFile() as trace,
    ):
        capture = Path(temp) / "probe.json"

        def launch(argv, *args, **kwargs):
            if "--worker" in argv:
                kwargs["stderr"] = trace
            return original(argv, *args, **kwargs)

        try:
            with (
                patch.object(admission, "perf_host", perf_cores),
                patch.dict(
                    os.environ,
                    SCREEN_MAC16="iq1-compact",
                    AX09_CAPTURE=str(capture),
                ),
                patch.object(subprocess, "Popen", launch),
            ):
                admission.admit(data["admission"])
                guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
                guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
                with guarded.warm.study.screen_mac16.server(
                    __file__, 16, False, data, expected_draft=False
                ) as client:
                    exercise(client, data, path)
        finally:
            if capture.is_file():
                data["calibration"] = load(capture)
            trace.seek(0)
            data["dispatch"] = [
                line.decode("ascii").strip()
                for line in trace
                if line.startswith(b"EvonInfer IQ1 Metal ")
            ]
            save(path, data)


def grade(data):
    """Replay every independent operand without letting later successes hide failures."""
    healthy(data["initial"])
    require(
        len(data["headroom"]) == EPOCHS + 1
        and all(
            len(group) == 3 and all(admission.allowed(s, 2) for s in group)
            for group in [data["admission"], *data["headroom"]]
        ),
        "Missing admission",
    )
    counts = Counter()
    failures = []
    elapsed = peak = 0
    ends = []
    for i, (row, (epoch, case, body, expected)) in enumerate(
        zip(data["rows"], schedule(), strict=True)
    ):
        healthy(row["health"])
        require(
            row["input_sha256"] == fingerprint(body)
            and row["epoch"] == epoch
            and row["case"] == (list(case) if case else None)
            and elapsed < row["elapsed_s"] < float("inf")
            and row["health"]["peak"] >= peak,
            "History changed",
        )
        elapsed = row["elapsed_s"]
        peak = row["health"]["peak"]
        if case is None:
            require(
                row["prompt"] == 27841
                and row["cached"] == 0
                and row["done"] is True
                and row["text"] == expected
                and not row["parts"]
                and row["finish"] == "stop",
                "Wrong long answer",
            )
            counts["long"] += 1
            ends.append(row["health"]["accounted"])
        else:
            try:
                grader.grade(row, case, expected)
                counts[case[-1]] += 1
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                AttributeError,
            ) as exc:
                failures.append(dict(index=i, error=type(exc).__name__))
    return dict(
        passed=counts,
        failures=failures,
        elapsed_s=elapsed,
        peak_bytes=peak,
        long_accounted_bytes=ends,
        screen_pass=not failures
        and counts == dict(long=3, schema=64, limit=64, recover=128)
        and ends[-1] <= ends[0] + 256 * (1 << 20),
        product_qualified=False,
    )


def audit(path):
    """Bind the complete service history to the calibrated Metal module."""
    folder = path.parents[1]
    plan = read_plan(folder)
    status, _ = read_receipt(path, plan, sha(folder / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    hashes = receipt["inputs_sha256"]
    control = load(ROOT / plan["inputs"]["admitted_service"])
    vote = data["calibration"]["choice"]
    report = adaptive.metal_route.grade(
        data["calibration"]["lines"], data["host"]
    )
    require(
        status == "complete"
        and plan["workload"] == "adaptive-iq1-endurance-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/adaptive_endurance.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and hashes["endurance"] == sha(Path(__file__))
        and all(
            sha(ROOT / plan["inputs"][key]) == value
            for key, value in hashes.items()
            if not plan["inputs"][key].startswith(".build/")
        )
        and receipt["hardware"] == data["host"] == control["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 * GIB)
        and data["startup"]["status"] == "pass"
        and data["startup"]["active"] == control["startup"]["active"]
        and data["startup"]["id"] != control["startup"]["id"]
        and vote["rows"] == [1024, 2048]
        and all(v["enabled"] for v in report["widths"].values())
        and all(vote[k] == v for k, v in report.items())
        and vote["module"]
        == hashes["libggml-metal.so"]
        == data["module"]
        == data["final_module"]
        == control["metal_sha256"]
        and "EvonInfer IQ1 Metal matrix rows=2048" in data["dispatch"]
        and set(data["dispatch"])
        <= {f"EvonInfer IQ1 Metal matrix rows={n}" for n in (1024, 2048)},
        "Unbound or inactive reader",
    )
    return grade(data)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        guarded.FOLDER = adaptive.DESTINATION
        raise SystemExit(adaptive.worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
