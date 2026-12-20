"""AX-05/08/09. Interrupt only a calibrated reader belonging to the test API."""

import ctypes
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import check_guarded_exit as grader
import guarded_reader_exit as study
import measure_adaptive_mma as adaptive
import measure_guarded_mma as guarded
import measure_short_admission as admission
import perf_cores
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

from evoninfer import hardware
from evoninfer.engine import gguf

PREFIX = [
    "/usr/bin/env",
    "EVON_MMA_GPU=Apple M2 Max",
    "EVON_MMA_ROWS=1024,2048",
]
ORIGINAL_INTERRUPT = study.interrupt


def executable(pid):
    """Resolve the live child after env has replaced itself."""
    buf = ctypes.create_string_buffer(4096)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    require(lib.proc_pidpath(pid, buf, len(buf)) > 0, "No live executable")
    return Path(os.fsdecode(buf.value))


def interrupt(reader, response, trace):
    """Validate the wrapper and running image before the original ownership checks."""
    process = reader.process
    require(
        process.poll() is None
        and process.args[:3] == PREFIX
        and executable(process.pid).samefile(
            adaptive.DESTINATION / "llama-server"
        ),
        "Wrong calibration or image",
    )
    child = SimpleNamespace(
        args=process.args[3:],
        poll=process.poll,
        kill=process.kill,
        wait=process.wait,
    )
    owned = SimpleNamespace(process=child, socket=reader.socket)
    yield from ORIGINAL_INTERRUPT(owned, response, trace)


def worker():
    """Capture each new child before it receives a request, without identifiers."""
    original = gguf.GgufBackend.worker
    sockets = set()
    launches = []

    def logged(backend):
        starts = backend.worker_starts
        child = original(backend)
        if starts != backend.worker_starts:
            profile = None
            if backend.store is not None:
                profile = backend.store.profile[-4:] == [
                    adaptive.metal_route.CACHE_NAMESPACE,
                    backend.reader.gpu,
                    hardware.os_build(),
                    list(backend.reader.widths),
                ]
            launches.append(
                dict(
                    number=backend.worker_starts,
                    fresh_socket=child.socket not in sockets,
                    empty_scope=child.prefix_scope is None,
                    mask=child.process.args[:3] == PREFIX,
                    rows=list(backend.reader.widths),
                    disk_profile=profile,
                )
            )
            sockets.add(child.socket)
            save(Path(os.environ["AX08_LAUNCHES"]), launches)
            validate(launches, backend.worker_starts)
        return child

    adapter = SimpleNamespace(
        worker=adaptive.worker,
        FOLDER=adaptive.DESTINATION,
        EXPERT=guarded.EXPERT,
    )
    with (
        patch.object(study, "guarded", adapter),
        patch.object(study, "interrupt", interrupt),
        patch.object(gguf.GgufBackend, "worker", logged),
    ):
        return study.worker()


def validate(launches, count):
    """Require a new session with unchanged execution and disk policy."""
    require(len(launches) == count and count > 0, "Missing launch evidence")
    disk = launches[0]["disk_profile"]
    for number, row in enumerate(launches, 1):
        require(
            type(row["number"]) is int
            and row["number"] == number
            and row["fresh_socket"] is True
            and row["empty_scope"] is True
            and row["mask"] is True
            and row["rows"] == [1024, 2048]
            and (disk is None or disk is True)
            and row["disk_profile"] is disk,
            "Reader identity or scope changed",
        )
    return disk


def run(path):
    """Keep admission samples, calibration and launch evidence even on failure."""
    require(not path.exists(), "Refusing to replace evidence")
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        capture = Path(tmp) / "vote.json"
        launches = Path(tmp) / "launches.json"
        try:
            with patch.object(admission, "perf_host", perf_cores):
                admission.admit(samples)
            with (
                patch.dict(
                    os.environ,
                    AX09_CAPTURE=str(capture),
                    AX08_LAUNCHES=str(launches),
                ),
                patch.object(study, "__file__", __file__),
            ):
                study.run(path)
        finally:
            data = load(path) if path.exists() else {}
            data["admission"] = samples
            if capture.exists():
                data["calibration"] = load(capture)
            if launches.exists():
                data["launches"] = load(launches)
            save(path, data)


def audit(path):
    """Bind the launch and recovery checks to the admitted service and probe."""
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
        and plan["workload"] == "adaptive-iq1-interruption-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/adaptive_reader_exit.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and hashes["interruption"]
        == audited_source(plan, "interruption", __file__)
        and hashes["pack"] == guarded.pack.EXPERT[1]
        and hashes["ngram"] == guarded.pack.NGRAM[1]
        and all(
            sha(ROOT / plan["inputs"][key]) == value
            for key, value in hashes.items()
            if not plan["inputs"][key].startswith(".build/")
        )
        and len(data["admission"]) == admission.SAMPLES
        and all(
            admission.allowed(s, admission.SECONDS) for s in data["admission"]
        )
        and receipt["hardware"] == data["host"] == control["host"]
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
        == data["metal_sha256"]
        == control["metal_sha256"],
        "Unbound or inactive reader",
    )
    disk = validate(data["launches"], 5)
    return dict(
        grader.grade(data),
        fresh_scopes=5,
        calibrated_launches=5,
        disk_profile=disk,
    )


if __name__ == "__main__":
    guarded.FOLDER = adaptive.DESTINATION
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
