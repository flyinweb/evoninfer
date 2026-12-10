"""Profile the target-verified decode of actual Qwen tool-call and result requests."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from array import array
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


def capture_frames():
    """Use the ordinary tool parser, transaction and grader to obtain native frames."""
    messages, tools, ticket, status, receipt, fingerprint = (
        benchmark.ticket_case(1208, 0, 160)
    )
    verified_argument.install()
    pool = create(16384, 4096, "off", 1)
    request = backend.LoggedSession.request
    frames, generated, terminals = [], [], []

    def record(self, payload, **kwargs):
        reply = request(self, payload, **kwargs)
        frames.append(dict(payload))
        generated.append(token_hash(reply["tokens"]))
        return reply

    def turn():
        start = len(frames)
        result = pool.execute(
            pool.prepare(
                dict(
                    model=config.MODEL,
                    user="bench-1208",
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
    return frames, generated, terminals, fingerprint


def replay(cmd, frames, terminal, profile, empty):
    """Start counters after final prefill and terminate the worker after that decode."""
    requests = [dict(r) for r in frames[: terminal + 1]]
    requests[-1].update(return_logits=True, profile_decode=profile)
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
    replies = [json.loads(line) for line in result.stdout.splitlines() if line]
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
    for phase in ("prefill", "final"):
        values = array("f", terminal_reply[phase + "_logits"])
        if len(values) != 248320 or not all(map(math.isfinite, values)):
            raise ValueError("Incomplete or nonfinite vocabulary")
        row[phase + "_scores_sha256"] = hashlib.sha256(
            values.tobytes()
        ).hexdigest()
    if profile:
        row["counters"] = metrics[0]
    return row


def main():
    """Check unprofiled and decode-only replays against the observed transaction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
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
        os.environ.pop("EVON_M2_EIGHT_PATH", None)
        if args.vector_reference:
            os.environ["EVON_M2_EIGHT_PATH"] = "vector"
        frames, output, terminals, ticket = capture_frames()
        report.update(
            ticket_sha256=ticket,
            graded_transaction=True,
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
                    source_output_sha256=output[i],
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
            row.update(replay(cmd, frames, idx, profile, empty))
            row["same_api_trajectory"] = (
                row["output_sha256"] == output[: idx + 1]
            )
            if not empty:
                identity = (
                    row["output_sha256"],
                    row["prefill_scores_sha256"],
                    row["final_scores_sha256"],
                )
                if not profile:
                    refs.setdefault(phase, identity)
                row["same_unprofiled_output_and_scores"] = (
                    identity == refs[phase]
                )
            save(args.output, report)
            print(
                row["phase"],
                "empty" if empty else ("profiled" if profile else "control"),
                row["output_tokens"],
                flush=True,
            )


if __name__ == "__main__":
    main()
