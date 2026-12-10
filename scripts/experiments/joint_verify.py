"""Exercise a terminal speculative suffix, rollback and the next native turn."""

import hashlib
import json
import os
import subprocess
import tempfile
from array import array
from functools import partial
from pathlib import Path

from evoninfer import config
from evoninfer.engine.sessions import ConversationPool
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command
from evoninfer.vendor.qwen4_tool_protocol import IM_END


def install():
    """Offer a terminal token only for the complete, target-verified syntax."""
    from experiments import verified_argument

    from evoninfer.engine import backend

    verified_argument.install()

    def terminal(plan):
        text = verified_argument.proposal(plan)
        return text + IM_END if text.endswith("\n</tool_call>") else text

    backend.request_proposal = terminal
    observe = ConversationPool.observe_native
    output = Path(os.environ["EVONINFER_HOME"]) / "joint-counters.jsonl"

    def record(self, result):
        observe(self, result)
        if result.get("joint_attempted"):
            with output.open("a") as stream:
                print(
                    json.dumps(
                        {
                            key: result.get(key, 0)
                            for key in (
                                "id",
                                "joint_verified",
                                "joint_target_seconds",
                                "joint_rollback_bytes",
                                "joint_hint_length",
                                "joint_matched_prefix",
                                "joint_snapshot_seconds",
                                "joint_restore_seconds",
                                "prefill_seconds",
                                "decode_seconds",
                                "prefill_tokens",
                            )
                            if key in result
                        }
                    ),
                    file=stream,
                )

    ConversationPool.observe_native = record


def summarize(reply):
    """Fingerprint generated IDs, expose the committed position and counters."""
    ids = reply["tokens"]
    return dict(
        generated=len(ids),
        ids_sha256=hashlib.sha256(array("I", ids).tobytes()).hexdigest(),
        eos=reply["eos"],
        cache_before=reply["cache_before"],
        cache_after=reply["cache_after"],
        joint_attempted=reply.get("joint_attempted", False),
        joint_verified=reply.get("joint_verified", 0),
        archive_misses=reply["qwen4_m2max_archive_misses"],
    )


def oracle(
    base,
    variant,
    bundle,
    candidate_bundle,
    report,
    checkpoint,
    *,
    diagnostic=None,
    serial_oracle=False,
    resident=False,
    resident_states=None,
):
    """Compare a fully verified proposal and two deliberate misses to a clean worker."""
    from measure_m2_prefill import native_input

    target, draft = config.model_path("target"), config.model_path("draft")
    ids, ticket = native_input()
    report["oracle"] = dict(ticket_sha256=ticket, arms=[])
    checkpoint()
    outputs = {}
    with model_lease(target):
        order = (
            ("control", base, bundle),
            ("joint", variant, candidate_bundle),
        )
        for label, build, archive in (
            order + order[::-1] if diagnostic or serial_oracle else order
        ):
            with tempfile.TemporaryDirectory() as home:
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(
                        ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_")
                    )
                }
                env.update(
                    EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
                    EVONINFER_HOME=home,
                    EVONINFER_QWEN4_M2MAX_BUNDLE=str(archive),
                    NANO_FUSED_RUNTIME="1",
                    NANO_SESSION_SLOTS="1",
                    NANO_PREFIX_CACHE="1",
                    NANO_PREFIX_HOT_MIB="4096",
                )
                command = native_command(
                    build / "native/bin/nano",
                    target,
                    16384,
                    knobs=config.DATA / "qwen4.json",
                    draft=draft,
                )
                arm = dict(name=label, cases=[])
                report["oracle"]["arms"].append(arm)
                checkpoint()
                with NativeSession(
                    command,
                    timeout=180,
                    popen=partial(subprocess.Popen, env=env),
                ) as worker:
                    query = dict(
                        tokens=ids,
                        max_tokens=96,
                        reset=True,
                        static_prefix=len(ids) - 31,
                        prefix_boundary=len(ids) - 31,
                        prefix_scope="suffix-rollback-oracle",
                        return_logits=False,
                    )
                    ordinary = worker.request(dict(query, id=1, verify_cap=1))
                    arm["warmup"] = summarize(ordinary)
                    checkpoint()
                    if label == "control":
                        teacher = ordinary["tokens"]
                    if not ordinary["eos"] or not 5 <= len(teacher) <= 48:
                        raise ValueError(
                            "The frozen tool turn must end inside the bounded proposal"
                        )
                    for i, kind in enumerate(
                        ("match", "early-miss", "late-miss")
                    ):
                        hint = teacher.copy()
                        if kind != "match":
                            at = 0 if kind == "early-miss" else len(hint) - 4
                            hint[at] = 1 if hint[at] != 1 else 2
                        tuning = {"hint_width": 32, "hint_ids": hint}
                        if serial_oracle and label == "control":
                            tuning = {"verify_cap": 1}
                        reply = worker.request(
                            dict(query, id=2 + 2 * i, **tuning)
                        )
                        state = (
                            diagnostic(worker, home, 100 + i)
                            if diagnostic and kind == "late-miss"
                            else None
                        )
                        first_state = (
                            resident_states(worker, home, 200 + i)
                            if resident_states
                            else None
                        )
                        next_tuning = {"verify_cap": 1}
                        if resident and label != "control":
                            # A known outside-the-target initial ID exercises resident rollback.
                            next_tuning = {
                                "hint_width": 32,
                                "hint_ids": [1, 1, teacher[-1]],
                            }
                        continuation = worker.request(
                            dict(
                                id=3 + 2 * i,
                                tokens=ids[-8:],
                                max_tokens=4,
                                return_logits=bool(diagnostic),
                                reset=False,
                                **next_tuning,
                            )
                        )
                        row = dict(
                            kind=kind,
                            hint_sha256=hashlib.sha256(
                                array("I", hint).tobytes()
                            ).hexdigest(),
                            first=summarize(reply),
                            continuation=summarize(continuation),
                        )
                        if resident:
                            if resident_states:
                                row["first_state"] = first_state
                                row["continuation_state"] = resident_states(
                                    worker, home, 210 + i
                                )
                                row["continuation_gate_calls"] = (
                                    continuation.get(
                                        "stable_gate_calls",
                                        continuation.get("eight_path_calls", 0),
                                    )
                                )
                            following = worker.request(
                                dict(
                                    id=50 + i,
                                    return_logits=bool(resident_states),
                                    tokens=ids[-3:],
                                    max_tokens=4,
                                    reset=False,
                                    verify_cap=1,
                                )
                            )
                            row["following"] = summarize(following)
                            if resident_states:
                                row["following_state"] = resident_states(
                                    worker, home, 220 + i
                                )
                                for field in ("prefill_logits", "final_logits"):
                                    values = array("f", following[field])
                                    if len(values) != 248320:
                                        raise ValueError(
                                            "Incomplete next-turn vocabulary"
                                        )
                                    row["following"][field + "_sha256"] = (
                                        hashlib.sha256(
                                            values.tobytes()
                                        ).hexdigest()
                                    )
                            row["rollback_bytes"] = continuation.get(
                                "joint_rollback_bytes", 0
                            )
                            if label != "control" and (
                                not continuation.get("joint_attempted")
                                or continuation["joint_verified"] != 0
                                or not 0 < row["rollback_bytes"] <= 256 << 20
                                or continuation["speculative_proposed"] != 0
                            ):
                                raise ValueError(
                                    "Resident state was not saved and restored on the forced mismatch"
                                )
                        if diagnostic:
                            if state:
                                row["live_state"] = state
                            row["native"] = {
                                k: reply[k]
                                for k in (
                                    "speculative_batches",
                                    "speculative_proposed",
                                    "speculative_accepted",
                                    "hint_rounds",
                                    "hint_accepted",
                                )
                            }
                            row["next_ids"] = continuation["tokens"]
                            for k in ("prefill_logits", "final_logits"):
                                scores = array("f", continuation[k])
                                row[k + "_sha256"] = hashlib.sha256(
                                    scores.tobytes()
                                ).hexdigest()
                        arm["cases"].append(row)
                        checkpoint()

                        def verdict(data):
                            return tuple(
                                data[k]
                                for k in (
                                    "generated",
                                    "ids_sha256",
                                    "eos",
                                    "cache_before",
                                    "cache_after",
                                )
                            )

                        results = (
                            verdict(row["first"]),
                            verdict(row["continuation"]),
                        )
                        if resident:
                            results += (verdict(row["following"]),)
                        if label == "control":
                            if serial_oracle:
                                row["matched_control"] = (
                                    outputs.setdefault(kind, results) == results
                                )
                                checkpoint()
                            else:
                                outputs[kind] = results
                        else:
                            checked = row["first"]["joint_attempted"] and row[
                                "first"
                            ]["joint_verified"] == (
                                len(hint) if kind == "match" else 0
                            )
                            if serial_oracle and kind != "match":
                                checked = (
                                    checked
                                    and reply["speculative_proposed"] == 0
                                    and reply["hint_rounds"] == 0
                                )
                            if serial_oracle and (
                                not checked
                                or row["first"]["ids_sha256"]
                                != arm["warmup"]["ids_sha256"]
                            ):
                                raise ValueError(
                                    f"Unverified result or non-serial replay during {kind}"
                                )
                            row["matched_control"] = (
                                checked and results == outputs[kind]
                            )
                            checkpoint()
                            if (
                                not row["matched_control"]
                                and not diagnostic
                                and not serial_oracle
                            ):
                                raise ValueError(
                                    f"Target or continuation diverged during {kind}"
                                )
                    if any(
                        row[part]["archive_misses"]
                        for row in arm["cases"]
                        for part in ("first", "continuation")
                    ):
                        raise ValueError(
                            "A required Metal pipeline was absent from the embedded archive"
                        )
