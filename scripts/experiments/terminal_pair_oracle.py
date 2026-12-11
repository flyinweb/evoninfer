"""Check an accepted EOS, a bad prefix and a rejected EOS on the real model."""

import os
import subprocess
import tempfile
from contextlib import contextmanager
from functools import partial

from experiments.joint_verify import summarize
from measure_m2_prefill import native_input

from evoninfer import config
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def hints(tokens):
    """Derive probes solely from an untimed greedy teacher in this oracle."""
    if not 5 <= len(tokens) <= 34:
        raise ValueError(
            "The native oracle needs a complete 5 to 34 token turn"
        )
    wrong = tokens.copy()
    wrong[0] = 1 if tokens[0] != 1 else 2
    return {
        "match": tokens,
        "early-miss": wrong,
        "premature-eos": tokens[:-2] + tokens[-1:],
    }


def state(response):
    """Preserve the exact output IDs and the state disposition after each call."""
    return summarize(response) | {
        "tokens": response["tokens"],
        "terminal_pairs": response["terminal_pairs"],
        "terminal_accepted": response["terminal_accepted"],
    }


def registered_input(build):
    """Resolve the normal tokenizer bootstrap against the measured worker."""
    previous = os.environ.get("EVONINFER_BUILD")
    os.environ["EVONINFER_BUILD"] = str(build)
    try:
        return native_input()
    finally:
        if previous is None:
            os.environ.pop("EVONINFER_BUILD")
        else:
            os.environ["EVONINFER_BUILD"] = previous


@contextmanager
def worker_for(build, *, trace=False):
    """Open one local model owner with the measured native assets."""
    target, draft = config.model_path("target"), config.model_path("draft")
    command = native_command(
        build / "native/bin/nano",
        target,
        16384,
        knobs=config.DATA / "qwen4.json",
        draft=draft,
    )
    with model_lease(target), tempfile.TemporaryDirectory() as home:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("NANO_", "NANOATTENTION_", "EVONINFER_", "FLINT_", "EVON_M2_")
            )
        }
        env.update(
            EVONINFER_HOME=home,
            EVON_VERIFY_READINESS="1" if trace else "0",
            EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
            EVONINFER_BUILD=str(build),
            EVONINFER_QWEN4_M2MAX_BUNDLE=str(build / "bundle"),
            NANO_FUSED_RUNTIME="1",
            NANO_SESSION_SLOTS="1",
            NANO_PREFIX_CACHE="0",
            EVON_M2_EIGHT_PATH="vector",
            EVON_M2_BOUNDED_SHORT="1",
        )
        with NativeSession(
            command, timeout=180, popen=partial(subprocess.Popen, env=env)
        ) as worker:
            yield worker


def run(build, report, checkpoint):
    """Use a fresh native worker and append a real continuation to every probe."""
    ids, ticket = registered_input(build)
    check = {"ticket_sha256": ticket, "cases": [], "passed": False}
    report["oracle"] = check
    checkpoint()
    with worker_for(build) as worker:
        initial = dict(
            tokens=ids, max_tokens=96, reset=True, return_logits=False
        )
        following = dict(
            tokens=ids[-3:],
            max_tokens=4,
            reset=False,
            verify_cap=1,
            return_logits=False,
        )
        teacher = worker.request(dict(initial, id=1, verify_cap=1))
        reference = [
            state(teacher),
            state(worker.request(dict(following, id=2))),
        ]
        check["reference"] = reference
        checkpoint()
        if not teacher["eos"]:
            raise ValueError("The greedy teacher did not reach EOS")
        probes = hints(teacher["tokens"])
        seq = 3
        for name, tokens in probes.items():
            for short in (False, True):
                row = dict(
                    probe=name,
                    short_terminal_hint=short,
                    hint_ids=tokens,
                    turns=[],
                )
                check["cases"].append(row)
                checkpoint()
                reply = worker.request(
                    dict(
                        initial,
                        id=seq,
                        hint_ids=tokens,
                        hint_width=len(tokens) - 2,
                        short_terminal_hint=short,
                    )
                )
                row["turns"].append(state(reply))
                checkpoint()
                row["turns"].append(
                    state(worker.request(dict(following, id=seq + 1)))
                )
                seq += 2
                fields = ("tokens", "eos", "cache_after", "archive_misses")
                expected = (
                    int(short and name != "early-miss"),
                    int(short and name == "match"),
                )
                row["passed"] = (
                    all(
                        t[f] == ref[f]
                        for t, ref in zip(row["turns"], reference, strict=True)
                        for f in fields
                    )
                    and row["turns"][1]["cache_before"]
                    == reference[1]["cache_before"]
                    and (
                        reply["terminal_pairs"],
                        reply["terminal_accepted"],
                    )
                    == expected
                    and all(t["archive_misses"] == 0 for t in row["turns"])
                )
                checkpoint()
    check["passed"] = len(check["cases"]) == 6 and all(
        r["passed"] for r in check["cases"]
    )
    checkpoint()
