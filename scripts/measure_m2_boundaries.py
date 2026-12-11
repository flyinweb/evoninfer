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


def short_continuations(
    native, home, ids, width, arm, checkpoint, *, suffix=None, caps=(0, 1, 4)
):
    """Replay the same eight incoming IDs and snapshot before any generated output."""
    source = dict(
        tokens=ids,
        reset=True,
        max_tokens=34,
        verify_cap=1,
        static_prefix=len(ids) - 31,
        prefix_boundary=len(ids) - 31,
        prefix_scope="m2-short-boundaries",
    )
    suffix = ids[-8:] if suffix is None else suffix
    reference = None
    for index, cap in enumerate(caps):
        seq = 1000 + index * 32
        base = native.request(dict(source, id=seq, return_logits=True))
        base_state = capture(native, home, seq + 1)
        origin = (
            base["tokens"],
            base_state["target"],
            base_state["draft_physical_sha256"],
        )
        if reference is None:
            reference = origin
            arm["origin"] = dict(tokens=base["tokens"], state=base_state)
        elif origin != reference:
            raise ValueError(
                "The reset native state changed before the continuation"
            )
        if len(base["tokens"]) != 34 or base_state["position"] != len(ids) + 34:
            raise ValueError("The frozen 34-token origin changed")
        for offset in range(0, len(suffix), width):
            last = offset + width == len(suffix)
            reply = native.request(
                dict(
                    id=seq + 2 + offset,
                    tokens=suffix[offset : offset + width],
                    reset=False,
                    max_tokens=cap if last else 0,
                    verify_cap=1,
                    return_logits=last,
                )
            )
        state = capture(native, home, seq + 16)
        before, after = [
            array("f", reply[key]) for key in ("prefill_logits", "final_logits")
        ]
        phase = "generated-" + str(cap)
        arm["phases"][phase] = dict(
            state=state,
            tokens=reply["tokens"],
            prefill_scores_sha256=hashlib.sha256(before.tobytes()).hexdigest(),
            scores_sha256=hashlib.sha256(after.tobytes()).hexdigest(),
            prefill_argmax=max(range(len(before)), key=before.__getitem__),
            submitted=len(suffix),
            chunk_width=width,
            archive_misses=reply["qwen4_m2max_archive_misses"],
        )
        if "eight_path_calls" in reply:
            arm["phases"][phase]["specialized_calls"] = reply[
                "eight_path_calls"
            ]
            arm["phases"][phase]["prefill_forwards"] = reply["prefill_forwards"]
        checkpoint()
        if (
            len(before) != 248320
            or len(after) != 248320
            or state["position"]
            != len(ids) + 34 + len(suffix) + len(reply["tokens"])
            or reply["qwen4_m2max_archive_misses"]
            or len(reply["tokens"]) > cap
            or (len(reply["tokens"]) < cap and not reply["eos"])
        ):
            raise ValueError(
                "Incomplete continuation or unexpected state position"
            )


def main():
    """Compare cold prefill, exact prefix restore and successive generated spans."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--short",
        action="store_true",
        help="Compare 8, 4 and 1 input rows at the first uncertain continuation",
    )
    modes.add_argument(
        "--operators",
        action="store_true",
        help="Keep the eight-row request and switch one native operation at a time",
    )
    modes.add_argument(
        "--hyper",
        action="store_true",
        help="Compare vector and barrier alternatives to a single five-to-eight-row hyper gate",
    )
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
    if args.short:
        profiles = {str(width): {} for width in (8, 4, 1)}
    if args.operators or args.hyper:
        experimental = Path(os.environ["EVON_EIGHT_BUILD"]).resolve()
        worker = experimental / "native/bin/nano"
        bundle = experimental / "bundle"
        report.update(
            native_sha256=digest(worker),
            bundle_files={
                p.name: digest(p) for p in bundle.iterdir() if p.is_file()
            },
        )
        profiles = {
            name: {}
            for name in (
                "original",
                "hyper",
                "projections",
                "convolution",
                "chunks",
            )
        }
    if args.hyper:
        profiles = {n: {} for n in ("original", "barrier", "vector")}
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
                if args.operators or args.hyper:
                    env["EVON_M2_EIGHT_PATH"] = name
                cmd = native_command(
                    worker, target, 16384, knobs=preset, draft=draft
                )
                arm = dict(profile=name, knobs=profiles[name], phases={})
                report["arms"].append(arm)
                save(args.output, report)
                with NativeSession(
                    cmd, timeout=180, popen=partial(subprocess.Popen, env=env)
                ) as native:
                    if args.hyper:
                        for width in (8, 5, 6, 7):
                            probe = dict(phases={})
                            arm.setdefault("widths", {})[str(width)] = probe
                            short_continuations(
                                native,
                                home,
                                ids,
                                width,
                                probe,
                                lambda: save(args.output, report),
                                suffix=ids[-width:],
                                caps=(0, 1, 4) if width == 8 else (0,),
                            )
                            if width == 8:
                                arm["origin"] = probe["origin"]
                            elif probe["origin"] != arm["origin"]:
                                raise ValueError(
                                    "The full source changed across suffix widths"
                                )
                            for name_of_phase, phase in probe["phases"].items():
                                arm["phases"][f"{width}/{name_of_phase}"] = (
                                    phase
                                )
                            # Each cell has already been checkpointed; retain one origin
                            # and one set of tensor fingerprints in the completed report.
                            del arm["widths"][str(width)]
                        del arm["widths"]
                        save(args.output, report)
                        print(
                            name, "captured all four suffix widths", flush=True
                        )
                        continue
                    if args.short or args.operators:
                        short_continuations(
                            native,
                            home,
                            ids,
                            int(name) if args.short else 8,
                            arm,
                            lambda: save(args.output, report),
                        )
                        print(
                            name,
                            "continuation captured before and after generation",
                            flush=True,
                        )
                        continue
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
    if args.operators or args.hyper:
        origins = [arm["origin"] for arm in report["arms"]]
        report["equal_origins"] = all(
            origin["state"]["target"] == origins[0]["state"]["target"]
            and origin["state"]["draft_physical_sha256"]
            == origins[0]["state"]["draft_physical_sha256"]
            and origin["tokens"] == origins[0]["tokens"]
            for origin in origins
        )
    save(args.output, report)


if __name__ == "__main__":
    main()
