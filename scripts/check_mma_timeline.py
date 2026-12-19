"""AX-03. Separate Metal envelopes, uncovered waits and charged reader IO."""

import base64
import json
import struct
import sys
import zlib
from pathlib import Path

from check_agent_32k import require
from check_guarded_mma import audit as guarded
from check_guarded_mma import environment
from check_mac16_delta import grade_execution
from check_mac16_spans import Span, duration, summarize
from check_mac16_stripe import outputs
from check_stable_mac16 import validate_primer
from perf_journal import ROOT, load, read_plan, read_receipt, sha

RECORD = struct.Struct("<13Q")
CONTROL = (
    ROOT
    / "docs/performance/experiments/mac16-core-mma/attempts/20261219T202532Z-eb084211"
)


def decode(row):
    """Reject truncated records, extra streams and inconsistent host clocks."""
    blob = base64.b64decode(row["ranges"], validate=True)
    stream = zlib.decompressobj()
    raw = stream.decompress(blob, 16 << 20)
    require(
        stream.eof
        and not stream.unused_data
        and len(raw) == row["trace_bytes"]
        and raw
        and len(raw) % RECORD.size == 0,
        "Invalid clock stream",
    )
    records = [
        (Span(*fields), ready) for *fields, ready in RECORD.iter_unpack(raw)
    ]
    require(all(0 < t <= r.start_ns for r, t in records), "Incompatible clocks")
    return records


def coverage(records):
    """Union ready-to-finish time minus the GPU union removes hidden waits."""
    gpu = duration([r for r, _ in records])
    envelope = duration([r._replace(start_ns=t) for r, t in records])
    return dict(gpu_s=gpu, exposed_ready_s=envelope - gpu)


def profile(row):
    """Leave the final four tokens, decode and overlapping waits out of bulk."""
    records = decode(row)
    rows = [r for r, _ in records]
    summary = summarize(rows, row["prompt"], row["prefill_s"], row["output"])
    bulk = {r.graph for r in rows if r.tokens >= 128}
    selected = [(r, t) for r, t in records if r.graph in bulk]
    clocks = coverage(selected)
    total = clocks["gpu_s"] + clocks["exposed_ready_s"]
    io = row["io"]
    require(
        row["cached"] == 0
        and total <= row["prefill_s"]
        and set(io) == {"read_bytes", "written_bytes", "pageins"}
        and all(type(n) is int and n >= 0 for n in io.values()),
        "Invalid budget or reader IO",
    )
    return dict(
        **summary,
        **clocks,
        remaining_s=row["prefill_s"] - total,
        request_io=io,
        batch_gpu_s=[
            duration([r for r, _ in selected if r.graph == g])
            for g in sorted(bulk)
        ],
    )


def audit(path):
    """Bind trace to the verified uninstrumented control, weights and API calls."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    inputs = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    base = load(CONTROL / "receipt.json")
    control = guarded(CONTROL)
    require(
        status == "complete"
        and digest
        and "error" not in data
        and plan["workload"] == "mac16-mma-timeline-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/measure_mma_timeline.py",
            "{output}",
        ]
        and all(
            inputs[k] == v
            for k, v in base["inputs_sha256"].items()
            if k != "libggml-metal.so"
        )
        and all(
            inputs[k] == sha(ROOT / plan["inputs"][k])
            for k in (
                "timeline",
                "timeline_build",
                "timeline_grade",
                "span_patch",
                "span_grade",
            )
        )
        and inputs["control_cases"] == base["case_sha256"]
        and inputs["control_receipt"] == sha(CONTROL / "receipt.json")
        and data["metal_sha256"]
        == inputs["libggml-metal.so"]
        != base["inputs_sha256"]["libggml-metal.so"]
        and data["pack_sha256"] == inputs["pack"]
        and data["mapped_pack"] is True
        and data["variant"] == "guarded"
        and data["dispatch"] == control["dispatch"],
        "Unbound timeline or fallback",
    )
    validate_primer(data)
    busy = environment(data)
    result = grade_execution(data, receipt)
    del result["launch_pass"], result["launch_to_first_action_s"]
    traces = {
        mode + "_" + c["kind"]: profile(c["calls"][0])
        for mode in ("cold", "warm")
        for c in data[mode]
    }
    return dict(
        **result,
        host_busy=busy,
        traces=traces,
        matching_guarded=outputs(data) == outputs(load(CONTROL / "cases.json")),
        diagnostic_only=True,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
