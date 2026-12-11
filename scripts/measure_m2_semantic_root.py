"""Measure cold and reused DFlash2 windows at a complete system-prefix boundary."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from array import array
from functools import partial
from pathlib import Path

from desktop_download import digest
from experiments.host_load import sample
from measure_m2_agent import CONTROL
from measure_m2_prefill import native_input
from measure_m2_state import capture
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def variant(ids, at):
    """Replace a token with a different existing token while preserving length."""
    copy = ids.copy()
    copy[at] = next(t for t in ids[at + 1 :] if t != ids[at])
    return copy


def probe(worker, home, ids, seq, scope, direct, boundary):
    """Validate cache position, collect native timing and snapshot future state."""
    before = sample()
    reply = worker.request(
        dict(
            id=seq,
            tokens=ids,
            reset=True,
            max_tokens=0,
            verify_cap=1,
            return_logits=True,
            prefix_scope=scope,
            static_prefix=boundary,
            prefix_boundary=boundary,
            semantic_root=direct,
        )
    )
    after = sample()
    scores = array("f", reply["prefill_logits"])
    if (
        reply["cache_after"] != len(ids)
        or len(scores) != 248320
        or not all(map(math.isfinite, scores))
        or reply["qwen4_m2max_archive_misses"]
        or reply["qwen4_m2max_embedded"] != 1
    ):
        raise ValueError("Incomplete native prefix or vocabulary")
    state = capture(worker, home, seq + 1)
    if state["position"] != len(ids) or len(state["target"]) != 102:
        raise ValueError("Incomplete live model state")
    return dict(
        input_sha256=hashlib.sha256(array("I", ids).tobytes()).hexdigest(),
        selected=max(range(len(scores)), key=scores.__getitem__),
        scores_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
        state=state,
        outside_before=before,
        outside_after=after,
        **{
            k: reply[k]
            for k in (
                "static_prefix_reused",
                "prefix_storage_bytes",
                "prefill_seconds",
                "prefill_forwards",
                "dispatches",
                "checkpoint_capture_rows",
                "prefix_budget_skips",
            )
        },
    )


def main():
    """Exercise matching, edited and isolated system histories on four fresh workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = json.loads(CONTROL.read_bytes())
    build = Path(os.environ["EVON_SEMANTIC_BUILD"]).resolve()
    binary, bundle = build / "native/bin/nano", build / "bundle"
    if hardware.identity() != base["hardware"] or (
        {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
        != base["bundle_files"]
    ):
        raise ValueError("Requires the original M2 Max Metal archive")
    ids, ticket = native_input()
    boundary = 3237
    if len(ids) != 3268:
        raise ValueError("Frozen Agent input changed")
    modified_tail = variant(ids, len(ids) - 4)
    modified_system = variant(modified_tail, 2500)
    target, draft = config.model_path("target"), config.model_path("draft")
    for label, path in (("MLX Q4", target), ("DFlash2", draft)):
        for f in model_files.catalog()[label]["files"]:
            model_files.verify_file(path / f["path"], f, lambda: None)
    cmd = native_command(
        binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
    )
    report = dict(
        hardware=base["hardware"],
        ticket_sha256=ticket,
        worker_sha256=digest(binary),
        arms=[],
    )
    save(args.output, report)
    with model_lease(target):
        for direct in (False, True, True, False):
            with tempfile.TemporaryDirectory() as temp:
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(
                        ("EVONINFER_", "NANO_", "NANOATTENTION_", "FLINT_")
                    )
                }
                env.update(
                    EVONINFER_HOME=temp,
                    EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
                    EVONINFER_QWEN4_M2MAX_BUNDLE=str(bundle),
                    NANO_FUSED_RUNTIME="1",
                    NANO_PREFIX_CACHE="1",
                    NANO_PREFIX_FIRST_TOKENS="2048",
                    NANO_PREFIX_HOT_MIB="4096",
                    NANO_SESSION_SLOTS="1",
                    NANO_DFLASH_DCUT="0",
                )
                arm = dict(direct=direct, phases={})
                report["arms"].append(arm)
                save(args.output, report)
                with NativeSession(
                    cmd, timeout=180, popen=partial(subprocess.Popen, env=env)
                ) as worker:
                    for index, (
                        name,
                        scope,
                        tokens,
                        policy,
                        length,
                    ) in enumerate(
                        (
                            ("warmup", "warmup", ids[:96], False, 0),
                            ("cold", "primary", ids, direct, boundary),
                            (
                                "same-system",
                                "primary",
                                modified_tail,
                                direct,
                                boundary,
                            ),
                            (
                                "edited-system",
                                "primary",
                                modified_system,
                                direct,
                                boundary,
                            ),
                            ("different-scope", "second", ids, False, boundary),
                            (
                                "ordinary-root-fallback",
                                "second",
                                modified_tail,
                                direct,
                                boundary,
                            ),
                        )
                    ):
                        arm["phases"][name] = probe(
                            worker,
                            temp,
                            tokens,
                            10 * index + 1,
                            scope,
                            policy,
                            length,
                        )
                        save(args.output, report)
                print(
                    "Finished all prefix states; semantic root enabled =",
                    direct,
                    flush=True,
                )


if __name__ == "__main__":
    main()
