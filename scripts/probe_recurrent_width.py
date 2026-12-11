"""Score one frozen recurrent prefix on the original worker at three verifier widths."""

import argparse
import hashlib
import heapq
import json
import os
import tempfile
from array import array
from pathlib import Path

import recurrent_agent
from desktop_download import digest
from perf_journal import save, utc
from probe_recurrent_verification import fingerprint

from evoninfer import config, hardware, model_files
from evoninfer.engine.load import create
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command

ROOT = Path(__file__).resolve().parents[1]
ORDER = (1, 4, 8, 8, 4, 1)
CONFIRMATION_ORDER = (8, 8, 4, 8, 8, 8, 8) * 4
MOE_ORDER = (0, 1, 2, 1, 0, 2) * 6
WINDOW = 8
POSITION = 20


def opening_ids():
    """Render the first seed-2610 request through the actual serving frontend."""
    manual = (ROOT / "scripts/fixtures/recurrent-runbook.txt").read_text()
    history = recurrent_agent.opening_history(manual, True)
    history.append(recurrent_agent.ticket_message("CI-2610-01"))
    pool = create(16384, 4096, "low", 8)
    try:
        _, plan = pool.prepare(
            dict(
                user="recurrent-width-probe",
                model=config.MODEL,
                messages=history,
                tools=recurrent_agent.TOOL,
                max_completion_tokens=512,
                reasoning_effort="low",
                temperature=0,
            )
        )
        return plan["ids"]
    finally:
        pool.gate.shutdown()
        pool.close()


def scores(values):
    """Record only the top two IDs, their margin and a full-vocabulary fingerprint."""
    first, second = heapq.nlargest(
        2, range(len(values)), key=values.__getitem__
    )
    return dict(
        top_id=first,
        runner_up=second,
        top_score=values[first],
        second_score=values[second],
        margin=values[first] - values[second],
        logits_sha256=hashlib.sha256(array("f", values).tobytes()).hexdigest(),
    )


def check_width(response, width, *, extra_token=False):
    """Confirm the requested layout from native batch, proposal and acceptance counts."""
    rounds = WINDOW // width
    expected = (
        (WINDOW - 1 + int(extra_token), 0, 0, 0, 0)
        if width == 1
        else (rounds, WINDOW - rounds, WINDOW - rounds, rounds, WINDOW - rounds)
    )
    fields = (
        "speculative_batches",
        "speculative_proposed",
        "speculative_accepted",
        "hint_rounds",
        "hint_accepted",
    )
    counters = {k: response[k] for k in fields}
    return counters, tuple(counters.values()) == expected


def replay(session, path, prefix, window, width, moe_mode=None):
    """Score the next live target row and independently generate its actual token."""
    frozen = dict(
        id=4,
        slot=0,
        reset=False,
        tokens=prefix[-1:],
        kv_in=str(path),
        hint_ids=window,
        hint_width=width if width > 1 else 0,
        verify_cap=width,
        temperature=0,
    )
    if moe_mode is not None:
        frozen["moe_mode"] = moe_mode
    scored = session.request(
        dict(frozen, max_tokens=WINDOW, return_logits=True)
    )
    generated = session.request(
        dict(frozen, max_tokens=WINDOW + 1, return_logits=True)
    )
    counters, actual_width = check_width(scored, width)
    emitted_counters, emitted_width = check_width(
        generated, width, extra_token=True
    )
    ranked = scores(scored["final_logits"])
    prefix_match = scored["tokens"] == window == generated["tokens"][:WINDOW]
    observed = generated["tokens"][WINDOW:]
    restored = all(
        r["cache_before"] == len(prefix) - 1 and r["prefill_tokens"] == 1
        for r in (scored, generated)
    )
    starting_sha = scores(scored["prefill_logits"])["logits_sha256"]
    emitted_starting_sha = scores(generated["prefill_logits"])["logits_sha256"]
    comparable = (
        actual_width
        and emitted_width
        and restored
        and prefix_match
        and starting_sha == emitted_starting_sha
        and len(observed) == 1
    )
    result = dict(
        width=width,
        confirmed_layout=actual_width,
        counters=counters,
        emitted_counters=emitted_counters,
        emitted_layout_confirmed=emitted_width,
        restored=restored,
        same_eight_tokens=prefix_match,
        emitted_sha256=fingerprint(scored["tokens"]),
        final_row=ranked,
        start_logits_sha256=starting_sha,
        emitted_start_logits_sha256=emitted_starting_sha,
        comparable=comparable,
        observed_next=observed[0] if len(observed) == 1 else None,
        eligible=comparable and observed == [ranked["top_id"]],
    )

    if moe_mode is not None:
        result.update(
            moe_mode=moe_mode,
            scored_dispatches=scored["dispatches"],
            emitted_dispatches=generated["dispatches"],
            margin_279_over_1301=scored["final_logits"][279]
            - scored["final_logits"][1301],
        )
    return result


def schedule(args):
    """Keep the complete interleaved arm order for each independent process."""
    if args.compare_moe:
        return [
            [(8, mode) for mode in order]
            for order in (MOE_ORDER, MOE_ORDER[::-1])
        ]
    orders = (
        (CONFIRMATION_ORDER, CONFIRMATION_ORDER[::-1])
        if args.confirm_eight
        else (ORDER, (8, 4, 1, 1, 4, 8))
    )
    return [[(width, None) for width in order] for order in orders]


def measure(args, directory, report):
    """Reuse a verified FP32 target and draft snapshot in two fresh native processes."""
    historical = json.loads(
        (ROOT / "docs/evidence/qwen4-agent-trajectory.json").read_text()
    )
    control = next(
        x
        for x in historical["fixed_input_controls"]["default2"]
        if x.get("output_position") == POSITION
    )
    reference = historical["arms"]["default1"]["rows"][0]["prompt_sha256"]
    target, draft = args.target.resolve(), args.draft.resolve()
    worker = args.build.resolve() / "native/bin/nano"
    if digest(worker) != historical["timed_worker_sha256"]:
        raise ValueError("Supply the original timed worker")
    host = hardware.identity()
    if (host["chip"], host["gpu_cores"], host["ram_bytes"]) != (
        "Apple M2 Max",
        38,
        96 << 30,
    ):
        raise ValueError("This study requires the 38-core 96 GiB M2 Max")
    for key in list(os.environ):
        if key.startswith(("EVONINFER_", "NANO_")):
            del os.environ[key]
    os.environ.update(
        EVONINFER_HOME=str(directory),
        EVONINFER_BUILD=str(args.build.resolve()),
        EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
        NANO_TARGET_DIR=str(target),
        NANO_DRAFT_DIR=str(draft),
        NANO_DFLASH_DCUT="0",
        NANO_DFLASH_COPY="0",
    )
    report.update(worker_sha256=digest(worker), hardware=host, revisions={})
    for name, path in (("MLX Q4", target), ("DFlash2", draft)):
        lock = model_files.catalog()[name]
        for entry in lock["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
        report["revisions"][name] = lock["revision"]
    prompt = opening_ids()
    report["prompt_sha256"] = fingerprint(prompt)
    if report["prompt_sha256"] != reference:
        raise ValueError(
            "Rendered first request differs from the archived native input"
        )
    command = native_command(
        worker, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    kv = directory / "frozen.kv"
    with NativeSession(command) as setup:
        ids = setup.request(
            dict(
                id=1,
                slot=0,
                reset=True,
                tokens=prompt,
                max_tokens=POSITION - 1,
                verify_cap=1,
            )
        )["tokens"]
        full = prompt + ids
        if (
            len(ids) != POSITION - 1
            or fingerprint(full) != control["prefix_sha256"]
        ):
            raise ValueError(
                "The generated predecessor differs from the archived prefix"
            )
        prefix, window = full[:-WINDOW], full[-WINDOW:]
        cold = setup.request(
            dict(
                id=2,
                slot=0,
                reset=True,
                tokens=full,
                max_tokens=1,
                verify_cap=1,
                return_logits=True,
            )
        )
        report["fresh_full_prefill"] = scores(cold["prefill_logits"])
        report["fresh_full_prefill"]["observed_next"] = cold["tokens"][0]
        setup.request(
            dict(
                id=3,
                slot=0,
                reset=True,
                tokens=prefix[:-1],
                max_tokens=0,
                kv_out=str(kv),
                kv_dtype="f32",
            )
        )
    report.update(
        prefix_sha256=fingerprint(full),
        checkpoint_tokens=len(prefix) - 1,
        checkpoint_sha256=digest(kv),
        draft_checkpoint_sha256=digest(Path(str(kv) + ".df2")),
    )
    save(args.output, report)
    for index, order in enumerate(schedule(args), start=1):
        with NativeSession(command) as session:
            for width, mode in order:
                arm = replay(session, kv, prefix, window, width, mode)
                report["arms"].append(dict(worker=index, **arm))
                save(args.output, report)
                print(
                    f"Worker {index}, width {width}, expert mode {mode}, eligible {arm['eligible']}, margin {arm['final_row']['margin']:.6f}",
                    flush=True,
                )


def main():
    """Write the fixed-prefix diagnostic without exporting the synthetic reasoning."""
    parser = argparse.ArgumentParser(description=__doc__)
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--compare-moe",
        action="store_true",
        help="Compare expert modes 0, 1 and 2 at fixed width eight.",
    )
    study.add_argument(
        "--confirm-eight",
        action="store_true",
        help="Run the preregistered eight-row confirmation with four-row controls.",
    )
    for name in ("build", "target", "draft", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    report = dict(
        schema=1,
        started_at=utc(),
        status="running",
        seed=2610,
        position=POSITION,
        arms=[],
    )
    save(args.output, report)
    try:
        with (
            model_lease(args.target),
            tempfile.TemporaryDirectory(prefix="evon-width-") as private,
        ):
            measure(args, Path(private), report)
        report["status"] = "complete"
    finally:
        if report["status"] == "running":
            report["status"] = "interrupted"
        report["ended_at"] = utc()
        save(args.output, report)


if __name__ == "__main__":
    main()
