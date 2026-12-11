"""Profile the target-verified decode of actual Qwen tool-call and result requests."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from array import array
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments import verified_argument
from experiments.host_load import sample
from measure_m2_agent import CONTROL
from perf_journal import save

from evoninfer import benchmark, config, hardware, model_files
from evoninfer.client import calls, tool_result
from evoninfer.engine import backend
from evoninfer.engine.load import create
from evoninfer.instance import model_lease
from evoninfer.vendor.qwen4_adapter import native_command


def token_hash(tokens):
    """Fingerprint the native vocabulary IDs throughout the actual trace."""
    return hashlib.sha256(array("I", tokens).tobytes()).hexdigest()


def active_archive(reply):
    """Require evidence from this native worker that it used the pinned archive."""
    status = {
        name: reply["qwen4_m2max_" + name]
        for name in ("embedded", "archive_hits", "archive_misses")
    }
    if (
        status["embedded"] != 1
        or status["archive_hits"] <= 0
        or status["archive_misses"]
    ):
        raise ValueError(
            f"Inactive or incomplete native Metal archive: {status}"
        )
    return status


def capture_frames(cmd, *, seed=1208, index=0, install_proposal=True):
    """Use the ordinary tool parser, transaction and grader to obtain native frames."""
    messages, tools, ticket, status, receipt, fingerprint = (
        benchmark.ticket_case(seed, index, 160)
    )
    if install_proposal:
        verified_argument.install()
    pool = create(16384, 4096, "off", 1)
    request = backend.LoggedSession.request
    frames, generated, terminals, native = [], [], [], []

    def record(self, payload, **kwargs):
        if self.process.args != cmd:
            raise ValueError("Source and replay native argument vectors differ")
        frame = deepcopy(payload)
        if kwargs.get("on_token") is not None:
            frame["stream"] = True
        reply = request(self, payload, **kwargs)
        frames.append(frame)
        generated.append(list(reply["tokens"]))
        native.append(
            dict(
                active_archive(reply),
                vector_gate_calls=reply.get("eight_path_calls"),
                bounded_prefills=reply.get("bounded_prefills", 0),
                bounded_verifies=reply.get("bounded_verifies", 0),
            )
        )
        return reply

    def turn():
        start = len(frames)
        result = pool.execute(
            pool.prepare(
                dict(
                    model=config.MODEL,
                    user=f"bench-{seed}",
                    messages=messages,
                    tools=tools,
                    temperature=0,
                    max_completion_tokens=256,
                    reasoning_effort="off",
                )
            )
        )
        (terminal,) = [
            i
            for i in range(start, len(frames))
            if frames[i]["id"] != 0 and frames[i].get("max_tokens", 0) > 0
        ]
        if terminal != len(frames) - 1:
            raise ValueError("Unexpected frame after the generated result")
        terminals.append(terminal)
        return result["choices"][0]["message"]

    try:
        with patch.object(backend.LoggedSession, "request", record):
            first = turn()
            answer = calls(first)
            if len(answer) != 1 or answer[0][1:] != (
                "read_ci_run",
                {"ticket": ticket},
            ):
                raise ValueError("Source tool selection failed")
            observation = {"status": status, "receipt": receipt}
            messages.extend(
                (
                    first,
                    tool_result(
                        answer[0][0], "read_ci_run", json.dumps(observation)
                    ),
                )
            )
            second = turn()
            if (
                second.get("tool_calls")
                or json.loads(second["content"]) != observation
            ):
                raise ValueError("Source tool-result grading failed")
    finally:
        pool.gate.shutdown()
        pool.close()
    return frames, generated, terminals, fingerprint, native


def replay(cmd, frames, terminal, profile, empty, readback=True):
    """Start counters after final prefill and terminate the worker after that decode."""
    requests = [dict(r) for r in frames[: terminal + 1]]
    if readback:
        requests[-1]["return_logits"] = True
    if profile:
        requests[-1]["profile_decode"] = True
    if empty:
        requests[-1]["max_tokens"] = 0
    start = sample()
    result = subprocess.run(
        cmd,
        input="".join(json.dumps(r) + "\n" for r in requests),
        text=True,
        capture_output=True,
        timeout=300,
        check=True,
    )
    end = sample()
    messages = [json.loads(line) for line in result.stdout.splitlines() if line]
    replies = [message for message in messages if "delta" not in message]
    if [r["id"] for r in replies] != [r["id"] for r in requests]:
        raise ValueError("Incomplete native replay")
    metrics = [
        json.loads(line)
        for line in result.stderr.splitlines()
        if line.startswith("{") and '"flint_kernel_profile"' in line
    ]
    if len(metrics) != int(profile):
        raise ValueError("Expected exactly one instrumented interval")
    terminal_reply = replies[-1]
    row = dict(
        outside_before=start,
        outside_after=end,
        native_frames=[
            dict(
                active_archive(reply),
                bounded_prefills=reply.get("bounded_prefills", 0),
                bounded_verifies=reply.get("bounded_verifies", 0),
            )
            for reply in replies
        ],
        output_sha256=[token_hash(r["tokens"]) for r in replies],
        output_tokens=len(terminal_reply["tokens"]),
        **{
            k: terminal_reply[k]
            for k in (
                "cache_before",
                "cache_after",
                "prefill_tokens",
                "prefill_seconds",
                "decode_seconds",
                "speculative_batches",
                "speculative_proposed",
                "speculative_accepted",
                "hint_rounds",
                "hint_accepted",
                "qwen4_m2max_archive_misses",
            )
        },
    )
    if "eight_path_calls" in terminal_reply:
        row["vector_gate_calls"] = terminal_reply["eight_path_calls"]
    scores = {}
    for phase in ("prefill", "final") if readback else ():
        values = array("f", terminal_reply[phase + "_logits"])
        if len(values) != 248320 or not all(map(math.isfinite, values)):
            raise ValueError("Incomplete or nonfinite vocabulary")
        row[phase + "_scores_sha256"] = hashlib.sha256(
            values.tobytes()
        ).hexdigest()
        scores[phase] = values
    if profile:
        row["counters"] = metrics[0]
    return row, scores, [r["tokens"] for r in replies]


def numerical_difference(reference, sample):
    """Report the scale and decision impact of a complete FP32 score difference."""
    deltas = [abs(a - b) for a, b in zip(reference, sample, strict=True)]
    return dict(
        changed_scores=sum(d != 0 for d in deltas),
        max_abs=max(deltas),
        rms=math.sqrt(math.fsum(d * d for d in deltas) / len(deltas)),
        reference_top1=max(range(len(reference)), key=reference.__getitem__),
        observed_top1=max(range(len(sample)), key=sample.__getitem__),
    )


def main():
    """Check unprofiled and decode-only replays against the observed transaction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bounded-short",
        action="store_true",
        help="Require the exact reviewed short-row worker and enable bounded verification",
    )
    parser.add_argument(
        "--audit-readback",
        action="store_true",
        help="Repeat the exact source frames with score readback disabled",
    )
    parser.add_argument(
        "--vector-reference",
        type=Path,
        help="Prior reviewed vector service with the exact Metal archive",
    )
    parser.add_argument(
        "--match-frames",
        type=Path,
        help="Prior reviewed source transaction with the exact frame fingerprints",
    )
    args = parser.parse_args()
    if bool(args.vector_reference) != bool(args.match_frames):
        parser.error("Provide both vector archive and original frame records")
    base = json.loads(CONTROL.read_bytes())
    build = Path(os.environ["EVON_DECODE_PROFILE_BUILD"]).resolve()
    bundle = build / "bundle"
    reference = base
    previous = None
    if args.vector_reference:
        reference, _ = reviewed(args.vector_reference)
        previous, _ = reviewed(args.match_frames)
    if args.bounded_short and (
        not args.vector_reference
        or reference.get("worker_sha256") != digest(build / "native/bin/nano")
        or not any(arm.get("bounded") for arm in reference.get("workers", ()))
    ):
        raise ValueError(
            "The exact reviewed bounded short-row worker is required"
        )
    if (
        reference["hardware"] != base["hardware"]
        or hardware.identity() != base["hardware"]
        or (
            {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
            != reference["bundle_files"]
        )
    ):
        raise ValueError("Requires the reference Mac and exact Metal archive")
    target, draft = config.model_path("target"), config.model_path("draft")
    for label, path in (("MLX Q4", target), ("DFlash2", draft)):
        for entry in model_files.catalog()[label]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    cmd = native_command(
        build / "native/bin/nano",
        target,
        16384,
        knobs=config.DATA / "qwen4.json",
        draft=draft,
    )
    report = dict(
        hardware=base["hardware"],
        worker_sha256=digest(build / "native/bin/nano"),
        runs=[],
    )
    save(args.output, report)
    with model_lease(target), tempfile.TemporaryDirectory() as temp:
        for k in tuple(os.environ):
            if k.startswith(
                ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_")
            ):
                del os.environ[k]
        os.environ.update(
            EVONINFER_HOME=temp,
            EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
            EVONINFER_BUILD=str(build),
            EVONINFER_QWEN4_M2MAX_BUNDLE=str(bundle),
            EVONINFER_SEMANTIC_PREFIX="1",
            EVONINFER_REQUEST_PROPOSALS="1",
            EVONINFER_CONTINUATION_REPAIR="1",
            NANO_PREFIX_FIRST_TOKENS="2048",
            NANO_PREFIX_HOT_MIB="4096",
            NANO_TARGET_DIR=str(target),
            NANO_DRAFT_DIR=str(draft),
            NANO_DFLASH_FIRST_TOOL_EXACT="1",
        )
        for key in tuple(os.environ):
            if key.startswith("EVON_M2_"):
                del os.environ[key]
        if args.bounded_short:
            os.environ["EVON_M2_BOUNDED_SHORT"] = "1"
        if args.vector_reference:
            os.environ["EVON_M2_EIGHT_PATH"] = "vector"
        frames, output, terminals, ticket, source_native = capture_frames(cmd)
        report.update(
            ticket_sha256=ticket,
            graded_transaction=True,
            source_native_frames=source_native,
            terminals=terminals,
            frames=[
                dict(
                    id=r["id"],
                    tokens=len(r["tokens"]),
                    tokens_sha256=token_hash(r["tokens"]),
                    hint_tokens=len(r.get("hint_ids", [])),
                    hint_sha256=token_hash(r.get("hint_ids", [])),
                    hint_width=r.get("hint_width", 0),
                    verify_cap=r.get("verify_cap", 0),
                    reset=r.get("reset", False),
                    source_output_sha256=token_hash(output[i]),
                )
                for i, r in enumerate(frames)
            ],
        )
        save(args.output, report)
        if previous:

            def inputs(data):
                return [
                    {
                        k: v
                        for k, v in frame.items()
                        if k != "source_output_sha256"
                    }
                    for frame in data["frames"]
                ]

            report["same_input_frames"] = inputs(previous) == inputs(report)
            save(args.output, report)
            if not report["same_input_frames"]:
                raise ValueError("Changed native input frames")
        refs = {}
        reference_scores = {}
        if args.audit_readback:
            report["exact_frame_sha256"] = [
                hashlib.sha256(
                    json.dumps(
                        r, sort_keys=True, separators=(",", ":")
                    ).encode()
                ).hexdigest()
                for r in frames
            ]
            report["unmodified_replays"] = []
            for idx in terminals[::-1] + terminals:
                row, _, generated = replay(
                    cmd, frames, idx, False, False, readback=False
                )
                row.update(
                    terminal=idx,
                    same_api_trajectory=generated == output[: idx + 1],
                )
                report["unmodified_replays"].append(row)
                save(args.output, report)
        order = (
            (0, True, True),
            (0, False, False),
            (1, False, False),
            (0, True, False),
            (1, True, False),
            (1, True, False),
            (0, True, False),
        )
        if args.vector_reference:
            order += ((1, False, False), (0, False, False))
        for phase, profile, empty in order:
            idx = terminals[phase]
            row = dict(
                phase=["tool-call", "tool-result"][phase],
                profiled=profile,
                empty=empty,
            )
            report["runs"].append(row)
            save(args.output, report)
            timing, scores, generated = replay(cmd, frames, idx, profile, empty)
            row.update(timing)
            row["same_api_trajectory"] = generated == output[: idx + 1]
            if not empty:
                expected, actual = output[idx], generated[-1]
                row["first_different_output_token"] = next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(expected, actual, strict=False)
                        )
                        if a != b
                    ),
                    min(len(expected), len(actual))
                    if len(expected) != len(actual)
                    else None,
                )
            if not empty:
                identity = (
                    row["output_sha256"],
                    row["prefill_scores_sha256"],
                    row["final_scores_sha256"],
                )
                if not profile:
                    refs.setdefault(phase, identity)
                    reference_scores.setdefault(phase, scores)
                row["same_unprofiled_output_and_scores"] = (
                    identity == refs[phase]
                )
                if args.audit_readback:
                    row["score_difference"] = {
                        key: numerical_difference(
                            reference_scores[phase][key], v
                        )
                        for key, v in scores.items()
                    }
            save(args.output, report)
            print(
                row["phase"],
                "empty" if empty else ("profiled" if profile else "control"),
                row["output_tokens"],
                flush=True,
            )


if __name__ == "__main__":
    main()
