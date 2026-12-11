"""Capture real two-turn tool frames and qualify complete native transactions against a serial worker."""

import hashlib
import math
import os
import subprocess
from array import array
from functools import partial
from pathlib import Path
from unittest.mock import patch

from desktop_download import digest
from perf_journal import save
from profile_m2_tool_decode import active_archive, capture_frames, token_hash

from evoninfer.vendor.coding_multiturn import NativeSession


def tool_frame(frame, tokens):
    """Admit just the service modes that this two-turn native probe implements."""
    if (
        frame.get("temperature", 0)
        or frame.get("lookup_width")
        or frame.get("verify_cap")
        or frame.get("moe_mode")
        or frame.get("max_thinking_tokens")
        or frame.get("images")
        or frame.get("presence_penalty")
        or frame.get("frequency_penalty")
        or frame.get("repetition_penalty", 1) != 1
        or not 0 < frame["max_tokens"] <= 256
        or not 0 < len(tokens) <= 64
        or not 0 < frame.get("hint_width", 0) <= 32
        or not frame.get("hint_ids")
    ):
        raise ValueError("Observed tool frame has unsupported native options")
    return dict(
        tokens=tokens,
        hint_ids=frame["hint_ids"],
        hint_width=frame["hint_width"],
        hint_after_start=bool(frame.get("hint_after_start", False)),
        limit=frame["max_tokens"],
    )


def final_state(reply, path, expected_position):
    """Hash actual terminal scores and both serialized models after a real completion."""
    scores = array("f", reply["final_logits"])
    active_archive(reply)
    if (
        len(scores) != 248320
        or not all(map(math.isfinite, scores))
        or reply["cache_after"] != expected_position
        or not reply["eos"]
        or reply["cancelled"]
        or not reply["tokens"]
    ):
        raise ValueError(
            "A graded native response did not reach its certified terminal position"
        )
    return dict(
        scores=hashlib.sha256(scores.tobytes()).hexdigest(),
        selected=max(range(len(scores)), key=scores.__getitem__),
        target=digest(path),
        draft=digest(Path(str(path) + ".df2")),
        position=expected_position,
    )


def prepare(
    cmd, env, home, build, target, draft, inputs, proofs, report, output, oracle
):
    """Take actual model calls through the grader, then recheck their exact shared-prefix replay."""
    live = dict(
        env,
        EVONINFER_HOME=str(home),
        EVONINFER_BUILD=str(build),
        NANO_TARGET_DIR=str(target),
        NANO_DRAFT_DIR=str(draft),
        NANO_PREFIX_FIRST_TOKENS="2048",
        NANO_PREFIX_HOT_MIB="4096",
        EVONINFER_SEMANTIC_PREFIX="1",
        EVONINFER_REQUEST_PROPOSALS="1",
        EVONINFER_CONTINUATION_REPAIR="1",
        NANO_DFLASH_FIRST_TOOL_EXACT="1",
    )
    transactions = {}
    root = home / "root.kv"
    serial = home / "ordinary-tool.kv"
    report["graded_jobs"] = []
    with patch.dict(os.environ, live, clear=True):
        for i in range(1, 6):
            frames, generated, terminals, fingerprint, _ = capture_frames(
                cmd, seed=1208, index=i, install_proposal=i == 1
            )
            source = next(c for c in report["cases"] if c["index"] == i)
            if (
                terminals != [1, 2]
                or len(frames) != 3
                or fingerprint != source["input_sha256"]
                or frames[1]["tokens"][3237:] != inputs[i]["tokens"]
                or frames[2].get("reset")
            ):
                raise ValueError(
                    "The actual graded ticket does not reproduce the registered suffix"
                )
            turns = [
                tool_frame(frames[1], inputs[i]["tokens"]),
                tool_frame(frames[2], frames[2]["tokens"]),
            ]
            outputs = [token_hash(generated[j]) for j in terminals]
            row = dict(
                index=i,
                input_sha256=fingerprint,
                source_outputs=outputs,
                turns=[
                    dict(
                        rows=len(t["tokens"]),
                        tokens_sha256=token_hash(t["tokens"]),
                        hints_sha256=token_hash(t["hint_ids"]),
                        hints=len(t["hint_ids"]),
                        hint_width=t["hint_width"],
                        hint_after_start=t["hint_after_start"],
                        limit=t["limit"],
                    )
                    for t in turns
                ],
                reference=[],
            )
            report["graded_jobs"].append(row)
            save(output, report)
            inputs[i]["job"] = dict(turns=turns, first_call=outputs[0])
            transactions[i] = (frames[1:], generated[1:], row)
    with NativeSession(
        cmd, timeout=240, popen=partial(subprocess.Popen, env=env)
    ) as worker:
        for i, (frames, expected, row) in transactions.items():
            position = 3237
            for j, frame in enumerate(frames):
                tokens = inputs[i]["job"]["turns"][j]["tokens"]
                options = dict(
                    frame,
                    id=i * 10 + j,
                    slot=0,
                    static_prefix=0,
                    prefix_boundary=0,
                    tokens=tokens,
                    reset=False,
                    stream=False,
                    kv_out=str(serial),
                    kv_dtype="f32",
                    return_logits=True,
                )
                if j == 0:
                    options["kv_in"] = str(root)
                result = worker.request(options)
                same = result["tokens"] == expected[j]
                position += len(tokens) + len(result["tokens"])
                state = final_state(result, serial, position)
                row["reference"].append(
                    dict(
                        state=state,
                        matches_graded=same,
                        tokens=token_hash(result["tokens"]),
                        count=len(result["tokens"]),
                        eos=result["eos"],
                        hint_accepted=result["hint_accepted"],
                        batches=result["speculative_batches"],
                    )
                )
                save(output, report)
                if not same:
                    raise ValueError(
                        "Serial shared-root replay changed the graded tool response"
                    )
            following = oracle(
                worker, serial, [state["selected"]], position, i * 10 + 2
            )
            row["following"] = following
            proofs[i] = dict(
                initial=state,
                following=following,
                outputs=row["source_outputs"],
            )
            save(output, report)
