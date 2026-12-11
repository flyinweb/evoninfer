"""Attribute the three natural Agent prefill shapes to real Metal kernels."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from array import array
from pathlib import Path

from desktop_download import digest
from experiments.host_load import sample
from measure_m2_agent import CONTROL
from measure_m2_prefill import native_input
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.qwen4_adapter import native_command

SHAPES = ((0, 2048), (2048, 3237), (3237, 3268))


def score(reply, begin, end):
    """Bind the whole vocabulary to a real continuation at its expected position."""
    values = array("f", reply["prefill_logits"])
    if (
        len(values) != 248320
        or not all(map(math.isfinite, values))
        or reply["cache_before"] != begin
        or reply["cache_after"] != end
        or reply["prefill_tokens"] != end - begin
        or not reply["qwen4_m2max_embedded"]
        or reply["qwen4_m2max_archive_misses"]
    ):
        raise ValueError("Unexpected position, vocabulary or Metal pipeline")
    return dict(
        scores_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
        selected=max(range(len(values)), key=values.__getitem__),
        dispatches=reply["dispatches"],
        prefill_seconds=reply["prefill_seconds"],
    )


def launch(cmd, env, requests, profiled):
    """Wait for native cleanup so all resolved timestamp counters reach stderr."""
    env = dict(env, FLINT_PROFILE="1" if profiled else "0")
    result = subprocess.run(
        cmd,
        env=env,
        input="".join(json.dumps(req) + "\n" for req in requests),
        text=True,
        capture_output=True,
        timeout=240,
        check=True,
    )
    replies = [json.loads(line) for line in result.stdout.splitlines() if line]
    if [r.get("id") for r in replies] != [r["id"] for r in requests]:
        raise ValueError("Incomplete native response sequence")
    counters = [
        json.loads(line)
        for line in result.stderr.splitlines()
        if line.startswith("{") and '"flint_kernel_profile"' in line
    ]
    if len(counters) != int(profiled):
        raise ValueError("Missing or duplicate Metal profiler output")
    return replies, counters[0] if profiled else None


def main():
    """Profile whole cold, cold remainder and restored suffix in opposite orders."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    control = json.loads(CONTROL.read_bytes())
    root = Path(os.environ["EVON_BASE_BUILD"]).resolve()
    binary = root / "native/bin/nano"
    archive = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    if (
        hardware.identity() != control["hardware"]
        or digest(binary) != control["native_sha256"]
        or {p.name: digest(p) for p in archive.iterdir() if p.is_file()}
        != control["bundle_files"]
    ):
        raise ValueError("Reference hardware, worker or Metal archive changed")
    ids, ticket = native_input()
    if len(ids) != SHAPES[-1][1]:
        raise ValueError("Frozen Agent serialization changed")
    target, draft = config.model_path("target"), config.model_path("draft")
    for role, path in (("MLX Q4", target), ("DFlash2", draft)):
        for file in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / file["path"], file, lambda: None)
    cmd = native_command(
        binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    report = dict(
        hardware=control["hardware"],
        ticket_sha256=ticket,
        references=[],
        arms=[],
    )
    save(args.output, report)
    with model_lease(target), tempfile.TemporaryDirectory() as home:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("FLINT_", "NANO_", "NANOATTENTION_", "EVONINFER_")
            )
        }
        env.update(
            EVONINFER_HOME=home,
            EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
            EVONINFER_QWEN4_M2MAX_BUNDLE=str(archive),
            NANO_FUSED_RUNTIME="1",
            NANO_DFLASH_DCUT="0",
            NANO_SESSION_SLOTS="1",
        )
        snapshots = {n: Path(home) / f"{n}.kv" for n in (2048, 3237)}
        requests = []
        for index, (begin, end) in enumerate(SHAPES):
            req = dict(
                id=index + 1,
                reset=begin == 0,
                tokens=ids[begin:end],
                max_tokens=0,
                return_logits=True,
                verify_cap=1,
            )
            if end in snapshots:
                req.update(kv_out=str(snapshots[end]), kv_dtype="f32")
            requests.append(req)
        replies, _ = launch(cmd, env, requests, False)
        for index, (begin, end) in enumerate(SHAPES):
            row = dict(
                begin=begin, end=end, **score(replies[index], begin, end)
            )
            if end in snapshots:
                row["target_sha256"] = digest(snapshots[end])
                row["draft_sha256"] = digest(Path(str(snapshots[end]) + ".df2"))
            report["references"].append(row)
            save(args.output, report)
        _, report["startup"] = launch(cmd, env, [], True)
        save(args.output, report)
        for order in (range(3), reversed(range(3))):
            for idx in order:
                begin, end = SHAPES[idx]
                req = {
                    k: v
                    for k, v in requests[idx].items()
                    if k not in ("kv_out", "kv_dtype")
                }
                if begin:
                    req["kv_in"] = str(snapshots[begin])
                row = dict(begin=begin, end=end, outside_before=sample())
                report["arms"].append(row)
                save(args.output, report)
                replies, counters = launch(cmd, env, [req], True)
                row.update(
                    score(replies[0], begin, end),
                    outside_after=sample(),
                    counters=counters,
                )
                reference = report["references"][idx]
                row["same_scores"] = all(
                    row[k] == reference[k]
                    for k in ("scores_sha256", "selected")
                )
                save(args.output, report)
                if (
                    not row["same_scores"]
                    or counters["failed_dispatches"]
                    or counters["invalid_dispatches"]
                    or counters["dispatches"] != counters["encoded_dispatches"]
                    or sum(k["count"] for k in counters["kernels"])
                    != counters["dispatches"]
                    or counters["dispatches"] < row["dispatches"]
                    or counters["total_us"] <= 0
                ):
                    raise ValueError(
                        "Incomplete counters or divergent reference scores"
                    )
                print(
                    begin,
                    end,
                    counters["timestamp_method"],
                    counters["dispatches"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
