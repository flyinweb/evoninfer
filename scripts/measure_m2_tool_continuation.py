"""Replay both verified widths on the complete real tool turn that changed format."""

import argparse
import hashlib
import json
import os
import tempfile
from functools import partial
from pathlib import Path
from unittest.mock import patch

import performance_lint as gate
from check_m2_uplift import reviewed
from desktop_download import digest
from experiments import verified_terminal
from experiments.host_load import wait_idle
from experiments.terminal_pair_oracle import worker_for
from measure_m2_http_queues import OWNER_WARM
from measure_m2_shard_layout import verify_models
from measure_m2_state import capture
from measure_m2_terminal_pair import MARKER, WIDE
from perf_journal import save
from profile_m2_tool_decode import active_archive, capture_frames, token_hash

from evoninfer import config, hardware, memory
from evoninfer.instance import model_lease
from evoninfer.vendor.qwen4_adapter import native_command

STUDY = gate.ROOT / "docs/performance/experiments/m2max-tool-continuation-state"


def recorded(report, profile):
    """Bind both original HTTP-native frames to the particular graded case."""
    arm = next(
        a
        for a in report["arms"]
        if a["seed"] == 1217 and a["profile"] == profile
    )
    case = next(c for c in arm["trial"]["cases"] if c["index"] == 1)
    measured = []
    for request in case["requests"]:
        (frame,) = [
            f
            for f in arm["frames"]
            if f["request_id"] == request["id"] and f["output_tokens"]
        ]
        measured.append(
            {
                key: frame[key]
                for key in (
                    "input_sha256",
                    "output_sha256",
                    "cache_before",
                    "cache_after",
                    "static_prefix",
                    "prefix_boundary",
                    "input_tokens",
                    "output_tokens",
                )
            }
        )
    if not case["passed"] or len(measured) != 2:
        raise ValueError(
            "Original HTTP ticket has no complete passing transaction"
        )
    return case["input_sha256"], measured


def recapture(build, home, target, draft):
    """Run the ordinary version of the exact job with its real tool observation."""
    cmd = native_command(
        build / "native/bin/nano",
        target,
        16384,
        knobs=config.DATA / "qwen4.json",
        draft=draft,
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("EVON_M2_", "EVONINFER_", "NANO_", "NANOATTENTION_", "FLINT_")
        )
    }
    env.update(
        EVONINFER_HOME=str(home),
        EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
        EVONINFER_BUILD=str(build),
        EVONINFER_QWEN4_M2MAX_BUNDLE=str(build / "bundle"),
        NANO_TARGET_DIR=str(target),
        NANO_DRAFT_DIR=str(draft),
        NANO_PREFIX_FIRST_TOKENS="2048",
        NANO_PREFIX_HOT_MIB="4096",
        EVONINFER_SEMANTIC_PREFIX="1",
        EVONINFER_REQUEST_PROPOSALS="1",
        EVONINFER_CONTINUATION_REPAIR="1",
        NANO_DFLASH_FIRST_TOOL_EXACT="1",
        EVON_M2_EIGHT_PATH="vector",
        EVON_M2_BOUNDED_SHORT="1",
    )
    with model_lease(target), patch.dict(os.environ, env, clear=True):
        verified_terminal.install(False)
        frames, outputs, terminals, ticket, native = capture_frames(
            cmd, seed=1217, index=1, install_proposal=False
        )
    if terminals != [1, 2] or len(frames) != 3:
        raise ValueError("Expected one initialization and two complete turns")
    return frames, outputs, native, ticket


def scores(values):
    """Retain the FP32 fingerprint and both candidates nearest the decision boundary."""
    import numpy as np

    data = np.asarray(values, dtype="<f4")
    if data.shape != (248320,) or not np.isfinite(data).all():
        raise ValueError("Incomplete or nonfinite Qwen scores")
    best = np.argpartition(data, -2)[-2:]
    top = sorted((int(i) for i in best), key=lambda i: (-float(data[i]), i))
    return dict(
        sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        top_two=top,
        margin=float(data[top[0]]) - float(data[top[1]]),
    )


def turn_record(reply):
    """Preserve every returned ID, verifier width and numerical boundary."""
    return dict(
        tokens=reply["tokens"],
        output_sha256=token_hash(reply["tokens"]),
        cache_before=reply["cache_before"],
        cache_after=reply["cache_after"],
        eos=reply["eos"],
        cancelled=reply["cancelled"],
        pressure=memory.pressure(),
        archive=active_archive(reply),
        prefill=scores(reply["prefill_logits"]),
        final=scores(reply["final_logits"]),
        rounds=reply["verify_rounds"],
        dropped=reply["verify_trace_dropped"],
    )


def run_worker(build, home, frames, order, group, expected, checkpoint):
    """Start both paths from the same native prefill and compare each complete reply."""
    with worker_for(build, trace=True) as worker:
        for profile in order:
            observation = dict(profile=profile, turns=[])
            group.append(observation)
            checkpoint()
            for i, frame in enumerate(frames):
                options = dict(frame, slot=0, stream=False, return_logits=True)
                if i == 0 and profile == WIDE:
                    options.update(
                        hint_width=len(frame["hint_ids"]),
                        short_terminal_hint=True,
                    )
                reply = worker.request(options)
                row = turn_record(reply)
                observation["turns"].append(row)
                before = expected[profile][i]
                row["matches_http"] = all(
                    row[k] == before[k]
                    for k in ("cache_before", "cache_after", "output_sha256")
                )
                if i == 0:
                    row["state"] = capture(worker, home, 100)
                    if row["state"]["position"] != 3302:
                        raise ValueError(
                            "Tool boundary was not at the original position"
                        )
                checkpoint()
                if (
                    row["pressure"] != 1
                    or row["cancelled"]
                    or not row["eos"]
                    or row["dropped"]
                ):
                    raise ValueError(
                        "Native replay did not finish under the registered conditions"
                    )


def differences(group):
    """Identify the first unequal token and every differing target state tensor."""
    arms = {r["profile"]: r["turns"] for r in group}
    a, b = arms[MARKER], arms[WIDE]
    left, right = a[0]["state"], b[0]["state"]
    if left["target"].keys() != right["target"].keys():
        raise ValueError("Target tensor directories differ")
    ids = a[1]["tokens"], b[1]["tokens"]
    first = next(
        (i for i in range(min(map(len, ids))) if ids[0][i] != ids[1][i]), None
    )
    if first is None and len(ids[0]) != len(ids[1]):
        first = min(map(len, ids))
    return dict(
        same_first_prefill=a[0]["prefill"] == b[0]["prefill"],
        same_first_tokens=a[0]["tokens"] == b[0]["tokens"],
        same_first_final=a[0]["final"] == b[0]["final"],
        different_first_tensors=[
            k for k, v in left["target"].items() if v != right["target"][k]
        ],
        same_first_draft=left["draft_physical_sha256"]
        == right["draft_physical_sha256"],
        same_followup_prefill=a[1]["prefill"] == b[1]["prefill"],
        first_changed_token=first,
        reproduced=all(t["matches_http"] for arm in arms.values() for t in arm),
    )


def main():
    """Check the exact prior inputs before replaying each independent worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    plan = json.loads((STUDY / "plan.json").read_bytes())
    prior, receipt = reviewed(gate.ROOT / plan["inputs"]["http_wide"])
    target, draft = config.model_path("target"), config.model_path("draft")
    identity = hardware.identity()
    worker_hash = digest(build / "native/bin/nano")
    if identity != prior["hardware"] or any(
        digest(Path(os.path.expandvars(plan["inputs"][k])))
        != receipt["inputs_sha256"][k]
        for k in ("worker", "archive", "manifest", "fusion")
    ):
        raise ValueError("Expected the previous HTTP build and reference Mac")
    verify_models(target, draft)
    ticket, control = recorded(prior, MARKER)
    candidate_ticket, candidate = recorded(prior, WIDE)
    if ticket != candidate_ticket or recorded(prior, OWNER_WARM) != (
        ticket,
        control,
    ):
        raise ValueError("Prior HTTP controls did not agree")
    expected = {MARKER: control, WIDE: candidate}
    report = dict(
        hardware=identity,
        worker_sha256=worker_hash,
        ticket_sha256=ticket,
        expected=expected,
        workers=[],
        reproduced=False,
    )
    checkpoint = partial(save, args.output, report)
    checkpoint()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory)
        wait_idle()
        frames, outputs, native, fixture = recapture(build, home, target, draft)
        report["source"] = dict(
            frames=frames, outputs=outputs, native=native, ticket=fixture
        )
        checkpoint()
        if (
            fixture != ticket
            or any(
                token_hash(f["tokens"]) != c["input_sha256"]
                or f.get("prefix_boundary", 0) != c["prefix_boundary"]
                or f.get("static_prefix", 0) != c["static_prefix"]
                for f, c in zip(frames[1:], control, strict=True)
            )
            or token_hash(outputs[1]) != control[0]["output_sha256"]
            or len(frames[1].get("hint_ids", [])) != 34
            or frames[1].get("hint_width") != 32
        ):
            raise ValueError(
                "Graded recapture does not match the recorded HTTP inputs and proposal"
            )
        for order in ((MARKER, WIDE), (WIDE, MARKER)):
            wait_idle()
            group = dict(arms=[])
            report["workers"].append(group)
            checkpoint()
            run_worker(
                build,
                home,
                frames[1:],
                order,
                group["arms"],
                expected,
                checkpoint,
            )
            group["difference"] = differences(group["arms"])
            checkpoint()
    report["reproduced"] = all(
        g["difference"]["reproduced"] for g in report["workers"]
    )
    checkpoint()
    print(
        "Independent exact HTTP trajectory replays:",
        report["reproduced"],
        flush=True,
    )


if __name__ == "__main__":
    main()
