"""Measure real short Qwen continuations from an independently verified checkpoint."""

import argparse
import json
import os
import subprocess
import tempfile
from functools import partial
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_agent import CONTROL
from measure_m2_prefill import native_input
from measure_m2_state import capture
from perf_journal import save
from profile_m2_agent_kernels import score
from profile_m2_tool_decode import active_archive, token_hash

from evoninfer import config, hardware, model_files
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command

PREFIX = 3237
WIDTHS = (1, 4, 8, 16, 31)


def observe(worker, start, ids, seq, **options):
    """Read every terminal score and the selection counter from this exact forward."""
    response = worker.request(
        dict(
            id=seq,
            tokens=ids,
            max_tokens=0,
            verify_cap=1,
            return_logits=True,
            **options,
        )
    )
    return dict(
        score(response, start, start + len(ids)),
        **active_archive(response),
        sparse_calls=response["sparse_calls"],
        direct=response["sparse_direct"],
        split_gate16_calls=response.get("split_gate16_calls", 0),
        split_projection_calls=response.get("split_projection_calls", 0),
        bounded_prefills=response.get("bounded_prefills", 0),
        bounded_verifies=response.get("bounded_verifies", 0),
    )


def main():
    """Retain opposite-order worker pairs and every warmup, timed call and continuation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--gate16",
        action="store_true",
        help="Isolate nine- to sixteen-row Q4 gates with staged attention in both arms",
    )
    modes.add_argument(
        "--bounded",
        action="store_true",
        help="Use eight-row forwards for the complete short continuation",
    )
    modes.add_argument(
        "--projection-pairs",
        type=Path,
        help="Compare the gate-only worker with split grouped projections against the bounded state reference",
    )
    args = parser.parse_args()
    widths = (8, 9, 12, 15, 16, 31) if (args.gate16 or args.bounded) else WIDTHS
    bounded_record = None
    if args.projection_pairs:
        widths = (*range(8, 17), 31)
        bounded_record, _ = reviewed(args.projection_pairs)
    reference, _ = reviewed(args.oracle)
    hardware_id = hardware.identity()
    if (
        hardware_id != json.loads(CONTROL.read_bytes())["hardware"]
        or hardware_id != reference["hardware"]
    ):
        raise ValueError("Requires the reference M2 Max")
    ids, ticket = native_input()
    if ticket != reference["ticket_sha256"] or len(ids) != PREFIX + max(WIDTHS):
        raise ValueError("Source ticket or token count changed")
    build = Path(os.environ["EVON_SPARSE_BUILD"]).resolve()
    target, draft = config.model_path("target"), config.model_path("draft")
    for label, path in (("MLX Q4", target), ("DFlash2", draft)):
        for file in model_files.catalog()[label]["files"]:
            model_files.verify_file(path / file["path"], file, lambda: None)
    cmd = native_command(
        build / "native/bin/nano",
        target,
        16384,
        knobs=config.DATA / "qwen4.json",
        draft=draft,
    )
    report = dict(
        hardware=hardware_id,
        ticket_sha256=ticket,
        input_sha256=token_hash(ids),
        worker_sha256=digest(build / "native/bin/nano"),
        archive_sha256=digest(build / "bundle/pipelines.metallib"),
        bundle_files={
            p.name: digest(p)
            for p in (build / "bundle").iterdir()
            if p.is_file()
        },
        origin=[],
        workers=[],
    )
    save(args.output, report)
    if bounded_record and any(
        report[k] != bounded_record[k]
        for k in ("hardware", "bundle_files", "ticket_sha256", "input_sha256")
    ):
        raise ValueError(
            "Earlier bounded oracle differs on the archive, hardware or full input"
        )
    with model_lease(target), tempfile.TemporaryDirectory() as home:
        path = Path(home)
        checkpoint = path / "prefix.kv"
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(
                ("EVONINFER_", "NANO_", "NANOATTENTION_", "FLINT_", "EVON_M2_")
            )
        }
        env.update(
            EVONINFER_HOME=home,
            EVONINFER_ENGINE_OWNER_PID=str(os.getpid()),
            EVONINFER_QWEN4_M2MAX_BUNDLE=str(build / "bundle"),
            NANO_FUSED_RUNTIME="1",
            NANO_DFLASH_DCUT="0",
            NANO_SESSION_SLOTS="1",
            EVON_M2_EIGHT_PATH="vector",
        )

        switch = (
            "EVON_M2_SPLIT_GATE16" if args.gate16 else "EVON_M2_DIRECT_SPARSE"
        )

        if args.bounded:
            switch = "EVON_M2_BOUNDED_SHORT"
        elif args.projection_pairs:
            switch = "EVON_M2_SPLIT_PROJECTIONS"
            env["EVON_M2_SPLIT_GATE16"] = "1"

        def launch(changed):
            return NativeSession(
                cmd,
                timeout=240,
                popen=partial(
                    subprocess.Popen,
                    env={**env, switch: "1" if changed else "0"},
                ),
            )

        with launch(False) as worker:
            for seq, (begin, end) in enumerate(((0, 2048), (2048, PREFIX)), 1):
                row = observe(
                    worker,
                    begin,
                    ids[begin:end],
                    seq,
                    reset=not begin,
                    kv_out=str(checkpoint),
                    kv_dtype="f32",
                )
                row.update(
                    target_sha256=digest(checkpoint),
                    draft_sha256=digest(Path(str(checkpoint) + ".df2")),
                )
                expected = reference["references"][seq - 1]
                row["matches_independent_origin"] = all(
                    row[key] == expected[key]
                    for key in (
                        "scores_sha256",
                        "target_sha256",
                        "draft_sha256",
                    )
                )
                report["origin"].append(row)
                save(args.output, report)
                if not row["matches_independent_origin"]:
                    raise ValueError(
                        "Origin scores or persisted state diverged"
                    )
        for index, changed in enumerate((False, True, True, False)):
            direct = changed and not (
                args.gate16 or args.bounded or args.projection_pairs
            )
            arm = dict(
                direct=direct,
                split_gate16=bool(args.projection_pairs)
                or (changed and args.gate16),
                split_projections=changed and bool(args.projection_pairs),
                bounded=changed and args.bounded,
                outside_before=sample(),
                cases=[],
            )
            report["workers"].append(arm)
            save(args.output, report)
            with launch(changed) as worker:
                for width in widths if index < 2 else reversed(widths):
                    entry = dict(
                        width=width,
                        input_sha256=token_hash(ids[PREFIX : PREFIX + width]),
                        trials=[],
                    )
                    arm["cases"].append(entry)
                    for rep in range(4):
                        seq = (width * 10 + rep) * 3
                        row = observe(
                            worker,
                            PREFIX,
                            ids[PREFIX : PREFIX + width],
                            seq,
                            kv_in=str(checkpoint),
                        )
                        row["warmup"] = rep == 0
                        entry["trials"].append(row)
                        save(args.output, report)
                        if row["direct"] != direct or (width < 31) != bool(
                            row["sparse_calls"]
                        ):
                            raise ValueError(
                                "Unexpected sparse kernel dispatch"
                            )
                        if args.gate16 and bool(row["split_gate16_calls"]) != (
                            changed and 9 <= width <= 16
                        ):
                            raise ValueError(
                                "Unexpected hyperconnection split count"
                            )
                        if args.bounded and row["bounded_prefills"] != int(
                            changed and 9 <= width <= 16
                        ):
                            raise ValueError(
                                "Unexpected number of bounded prefills"
                            )
                        if args.projection_pairs:
                            eligible = 9 <= width <= 16
                            if (
                                bool(row["split_gate16_calls"]) != eligible
                                or bool(row["split_projection_calls"])
                                != (changed and eligible)
                                or row["bounded_prefills"] != 0
                            ):
                                raise ValueError(
                                    "Wrong gate, projection or input path"
                                )
                    entry["terminal_state"] = capture(worker, path, seq + 1)
                    follow = ids[PREFIX + width] if width < 31 else ids[-1]
                    entry["continuation"] = observe(
                        worker, PREFIX + width, [follow], seq + 2
                    )
                    entry["continuation_state"] = capture(worker, path, seq + 3)
                    if (
                        (args.bounded or args.projection_pairs)
                        and not changed
                        and 9 <= width <= 16
                    ):
                        external = {}
                        entry["separate_requests"] = external
                        external["first"] = observe(
                            worker,
                            PREFIX,
                            ids[PREFIX : PREFIX + 8],
                            seq + 10,
                            kv_in=str(checkpoint),
                        )
                        external["second"] = observe(
                            worker,
                            PREFIX + 8,
                            ids[PREFIX + 8 : PREFIX + width],
                            seq + 11,
                        )
                        external["terminal_state"] = capture(
                            worker, path, seq + 12
                        )
                        external["continuation"] = observe(
                            worker, PREFIX + width, [follow], seq + 13
                        )
                        external["continuation_state"] = capture(
                            worker, path, seq + 14
                        )
                    save(args.output, report)
            arm["outside_after"] = sample()
            save(args.output, report)
            print(
                "Finished",
                switch if changed else "control",
                "worker",
                index,
                flush=True,
            )


if __name__ == "__main__":
    main()
