"""Locate the first unequal native state during an ordinary Qwen continuation."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from array import array
from functools import partial
from pathlib import Path

from desktop_download import digest
from measure_m2_agent import CONTROL
from measure_m2_prefill import native_input
from measure_m2_state import capture
from perf_journal import save

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command


def state_difference(left, right):
    """Compare live tensors, generated IDs and scores at each matching boundary."""
    if list(left) != list(right):
        raise ValueError("Inconsistent phase order")
    result = {}
    for name, a in left.items():
        b = right[name]
        ta, tb = a["state"]["target"], b["state"]["target"]
        if ta.keys() != tb.keys():
            raise ValueError("The state directories describe different tensors")
        result[name] = dict(
            different_tensors=[k for k in ta if ta[k] != tb[k]],
            different_scores=a["scores_sha256"] != b["scores_sha256"],
            different_tokens=a["tokens"] != b["tokens"],
            positions=[a["state"]["position"], b["state"]["position"]],
        )
    return result


def main():
    """Compare cold prefill, exact prefix restore and successive generated spans."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build = Path(os.environ["EVON_BASE_BUILD"]).resolve()
    bundle = Path(os.environ["EVON_BASE_BUNDLE"]).resolve()
    reference = json.loads(CONTROL.read_bytes())
    worker = build / "native/bin/nano"
    if (
        hardware.identity() != reference["hardware"]
        or digest(worker) != reference["native_sha256"]
        or {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
        != reference["bundle_files"]
    ):
        raise ValueError("Reference Mac, worker or archive changed")
    target, draft = config.model_path("target"), config.model_path("draft")
    for role, path in (("MLX Q4", target), ("DFlash2", draft)):
        for entry in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    ids, fingerprint = native_input()
    if (
        len(ids) != 3268
        or fingerprint
        != reference["trials"][0]["fused"]["cases"][0]["input_sha256"]
    ):
        raise ValueError("Frozen native input changed")
    report = dict(
        hardware=hardware.identity(), input_sha256=fingerprint, arms=[]
    )
    save(args.output, report)
    profiles = {
        "control": {},
        "ungated": {"d2_gate": False, "d2_spin": False},
        "ordered-scratch": {"concurrent_scratch": False},
    }
    ordinary = json.loads((config.DATA / "qwen4.json").read_bytes())
    with model_lease(target):
        for name in (*profiles, *reversed(profiles)):
            with tempfile.TemporaryDirectory() as home:
                preset = Path(home) / "profile.json"
                preset.write_text(json.dumps({**ordinary, **profiles[name]}))
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(
                        ("EVONINFER_", "NANO_", "NANOATTENTION_", "FLINT_")
                    )
                }
                env.update(
                    EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
                    EVONINFER_HOME=home,
                    EVONINFER_QWEN4_M2MAX_BUNDLE=str(bundle),
                    NANO_FUSED_RUNTIME="1",
                    NANO_PREFIX_CACHE="1",
                    NANO_PREFIX_HOT_MIB="4096",
                    NANO_SESSION_SLOTS="1",
                )
                cmd = native_command(
                    worker, target, 16384, knobs=preset, draft=draft
                )
                arm = dict(profile=name, knobs=profiles[name], phases={})
                report["arms"].append(arm)
                save(args.output, report)
                with NativeSession(
                    cmd, timeout=180, popen=partial(subprocess.Popen, env=env)
                ) as native:
                    for seq, (phase, cap) in enumerate(
                        (
                            ("cold", 0),
                            ("prefix-hit", 0),
                            ("token-1", 1),
                            ("token-8", 8),
                            ("token-34", 34),
                            ("next-turn", 4),
                        ),
                        1,
                    ):
                        initial = phase != "next-turn"
                        query = dict(
                            tokens=ids if initial else ids[-8:],
                            reset=initial,
                            max_tokens=cap,
                            verify_cap=1,
                            return_logits=True,
                            id=seq,
                        )
                        if initial:
                            query.update(
                                static_prefix=len(ids) - 31,
                                prefix_boundary=len(ids) - 31,
                                prefix_scope="m2-boundary-oracle",
                            )
                        reply = native.request(query)
                        state = capture(native, home, seq + 100)
                        scores = array("f", reply["final_logits"])
                        matched = reply["static_prefix_reused"]
                        arm["phases"][phase] = dict(
                            state=state,
                            scores_sha256=hashlib.sha256(
                                scores.tobytes()
                            ).hexdigest(),
                            tokens=reply["tokens"],
                            prefix_reused=matched,
                            submitted=len(query["tokens"]),
                            archive_misses=reply["qwen4_m2max_archive_misses"],
                        )
                        save(args.output, report)
                        if (
                            len(scores) != 248320
                            or len(reply["tokens"]) > cap
                            or (len(reply["tokens"]) < cap and not reply["eos"])
                            or state["position"] != reply["cache_after"]
                            or reply["qwen4_m2max_archive_misses"]
                            or matched
                            != (
                                len(ids) - 31
                                if initial and phase != "cold"
                                else 0
                            )
                        ):
                            raise ValueError(
                                f"Invalid checkpoint workload at {phase}"
                            )
                print(name, "six boundaries captured", flush=True)
    report["independent_repeats"] = {
        name: state_difference(
            *(a["phases"] for a in report["arms"] if a["profile"] == name)
        )
        for name in profiles
    }
    save(args.output, report)


if __name__ == "__main__":
    main()
