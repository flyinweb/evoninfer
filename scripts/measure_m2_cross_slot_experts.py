"""Measure routed Q4 weight reuse across four real, independently verified CI suffixes."""

import argparse
import base64
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import tempfile
from array import array
from collections import Counter
from functools import partial
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from experiments.host_load import sample
from measure_m2_prefill import native_input
from measure_m2_private_lanes import oracle
from measure_m2_shard_layout import verify_models, worker_environment
from perf_journal import save
from profile_m2_agent_kernels import score
from profile_m2_tool_decode import active_archive, token_hash

from evoninfer import config, hardware
from evoninfer.instance import model_lease
from evoninfer.vendor.coding_multiturn import NativeSession
from evoninfer.vendor.qwen4_adapter import native_command

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "docs/performance/experiments/m2max-cross-slot-experts"
LAYERS, ROWS, TOP_K, HIDDEN, INTER = 40, 31, 8, 2048, 512
PREFIX = 3237


def capture_files(directory, case):
    """Retain the lossless uint8 route IDs and hash every replay input and reference."""
    path = directory / "capture.bin"
    geometry = json.loads(path.with_suffix(".bin.json").read_bytes())
    words = path.read_bytes()
    route_size = LAYERS * ROWS * TOP_K * 4
    x_size = ROWS * HIDDEN * 4
    if (
        len(geometry) != LAYERS
        or geometry[0] != {"row0": 0, "rows": ROWS, "wide": True}
        or len(words) != route_size + x_size + ROWS * TOP_K * INTER * 4
    ):
        raise ValueError(
            "Unexpected target activation shapes or gate/up dispatch"
        )
    routes = array("I", words[:route_size])
    counts, compact = [], bytearray()
    for layer, dimensions in enumerate(geometry):
        first, count = dimensions["row0"], dimensions["rows"]
        if not 0 <= first < ROWS or count != ROWS - first:
            raise ValueError(f"Invalid route coverage at layer {layer}")
        start = layer * ROWS * TOP_K
        if any(
            value != 0xFFFFFFFF
            for value in routes[start : start + first * TOP_K]
        ):
            raise ValueError("Skipped rows changed the sentinel")
        selected = routes[start + first * TOP_K : start + ROWS * TOP_K]
        for row in range(0, len(selected), TOP_K):
            ids = selected[row : row + TOP_K]
            if max(ids) >= 256 or len(set(ids)) != TOP_K:
                raise ValueError(
                    f"Invalid routed IDs at layer {layer} row {row // TOP_K}"
                )
        counts.append(Counter(selected))
        compact.extend(bytes(selected.tolist()))
    layers = [
        words[: ROWS * TOP_K * 4],
        words[route_size : route_size + x_size],
        words[route_size + x_size :],
    ]
    for name, blob in zip(("routes", "x", "out"), layers, strict=True):
        if name != "routes" and not all(map(math.isfinite, array("f", blob))):
            raise ValueError("Nonfinite native activation")
        (directory / f"lane-{case['index']}-{name}").write_bytes(blob)
        case[name + "_sha256"] = hashlib.sha256(blob).hexdigest()
    case.update(
        geometry=geometry,
        routes_u8_base64=base64.b64encode(compact).decode("ascii"),
        capture_sha256=digest(path),
    )
    return counts


def tensor_files(target, directory):
    """Extract the six complete immutable Q4 tensors from catalog-verified shards."""
    index = json.loads((target / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    result = {}
    for projection in ("gate_proj", "up_proj"):
        for field, columns, dtype in (
            ("weight", 256, "U32"),
            ("scales", 32, "BF16"),
            ("biases", 32, "BF16"),
        ):
            name = projection + "." + field
            key = "model.layers.0.mlp.switch_mlp." + name
            shard = index[key]
            with (target / shard).open("rb") as stream:
                size = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(size))[key]
                if (
                    header["shape"] != [256, INTER, columns]
                    or header["dtype"] != dtype
                ):
                    raise ValueError("Unexpected native expert tensor " + key)
                start, end = header["data_offsets"]
                stream.seek(8 + size + start)
                value = stream.read(end - start)
            if len(value) != 256 * INTER * columns * (
                4 if dtype == "U32" else 2
            ):
                raise ValueError("Truncated routed weight tensor")
            (directory / name).write_bytes(value)
            result[key] = dict(
                shard=shard,
                bytes=len(value),
                sha256=hashlib.sha256(value).hexdigest(),
            )
    return result


def buckets(counter):
    """Match the exact one-, two-, three- and four-row task counts in the Metal kernel."""
    result = [0, 0, 0, 0]
    for n in counter.values():
        full, rest = divmod(n, 4)
        result[3] += full
        if rest:
            result[rest - 1] += 1
    return result


def geometry(counts, lanes):
    """Separate actual route overlap from the maximum unique-bank reduction."""
    layers = []
    for layer in range(LAYERS):
        separate = [c[layer] for c in counts[:lanes]]
        pooled = sum(separate, Counter())
        layers.append(
            dict(
                layer=layer,
                routed_pairs=pooled.total(),
                independent_distinct=sum(map(len, separate)),
                pooled_distinct=len(pooled),
                independent_buckets=[buckets(c) for c in separate],
                pooled_buckets=buckets(pooled),
            )
        )
    return layers


def projection_result(events, expected):
    """Check every output, Metal group census and the paired timing decision."""
    pairs = {}
    valid = True
    for event in events:
        pooled = event["pooled"]
        wanted = (
            [expected["pooled_buckets"]]
            if pooled
            else expected["independent_buckets"]
        )
        if (
            event["buckets"] != wanted
            or not all(
                0 < event[k] < 5000
                for k in ("wall_ms", "gpu_ms", "including_encode_ms")
            )
            or len(event["verdicts"]) != event["lanes"]
        ):
            raise ValueError(
                "The GPU did not execute the expected independent rows"
            )
        for i, row in enumerate(event["verdicts"], 1):
            if row["ticket"] != i or row["values"] != ROWS * TOP_K * INTER:
                raise ValueError("An output lane or routed channel is missing")
            valid &= row["nonfinite"] == 0 and row["outside_tolerance"] == 0
        pair = pairs.setdefault(event["pair"], {})
        if pooled in pair or event["warmup"] != (event["pair"] == 0):
            raise ValueError("Unmatched projection sample")
        pair[pooled] = event
    if set(pairs) != set(range(7)) or any(
        set(pair) != {False, True} for pair in pairs.values()
    ):
        raise ValueError("Incomplete projection crossover")
    gain = {
        name: statistics.median(
            pairs[p][False][name] / pairs[p][True][name] - 1
            for p in range(1, 7)
        )
        for name in ("wall_ms", "gpu_ms", "including_encode_ms")
    }
    reduced = sum(expected["pooled_buckets"]) < sum(
        map(sum, expected["independent_buckets"])
    )
    return dict(
        outputs_pass=valid,
        fewer_groups=reduced,
        median_paired_gain=gain,
        advances=valid
        and reduced
        and gain["gpu_ms"] >= 0.10
        and gain["wall_ms"] > 0,
    )


def main():
    """Qualify native state and real routes before timing the two Metal implementations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = json.loads((STUDY / "plan.json").read_bytes())["inputs"]
    reference, _ = reviewed(ROOT / paths["reference"])
    archive_control, _ = reviewed(ROOT / paths["archive_control"])
    build = Path(os.environ["EVON_LAYOUT_BUILD"]).resolve()
    probe = Path(os.environ["EVON_CROSS_SLOT_PROBE"]).resolve()
    os.environ["EVONINFER_BUILD"] = str(build)
    bundle = build / "bundle"
    files = {p.name: digest(p) for p in bundle.iterdir() if p.is_file()}
    host = hardware.identity()
    if (
        host != reference["hardware"]
        or host != archive_control["hardware"]
        or files != archive_control["bundle_files"]
    ):
        raise ValueError("Reference hardware or exact timing archive differs")
    target, draft = config.model_path("target"), config.model_path("draft")
    binary = build / "native/bin/nano"
    report = dict(
        hardware=host,
        bundle_files=files,
        worker_sha256=digest(binary),
        probe_sha256=digest(probe),
        source_sha256=digest(ROOT / paths["reference"]),
        roots=[],
        cases=[],
        geometry={},
        series=[],
    )
    write = partial(save, args.output, report)
    write()
    with model_lease(target), tempfile.TemporaryDirectory() as tmp:
        verify_models(target, draft)
        folder = Path(tmp)
        root = folder / "root.kv"
        capture = folder / "capture.bin"
        ids, _ = native_input()
        cmd = native_command(
            binary, target, 16384, knobs=config.DATA / "qwen4.json", draft=draft
        )
        env = dict(
            worker_environment(tmp, bundle), EVON_M2_ROUTE_CAPTURE=str(capture)
        )
        counts = []
        with NativeSession(
            cmd, timeout=240, popen=partial(subprocess.Popen, env=env)
        ) as worker:
            for seq, (lo, hi) in enumerate(((0, 2048), (2048, PREFIX)), 1):
                result = oracle(worker, root, ids[lo:hi], lo, seq, reset=not lo)
                report["roots"].append(result)
                write()
                if result != reference["origin"][seq - 1]:
                    raise ValueError("Independent checkpoint state differs")
            for i in range(1, 5):
                expected = next(
                    c for c in reference["cases"] if c["index"] == i
                )
                tokens, fingerprint = native_input(1208, i)
                suffix = tokens[PREFIX:]
                if (
                    tokens[:PREFIX] != ids[:PREFIX]
                    or len(suffix) != ROWS
                    or fingerprint != expected["input_sha256"]
                    or token_hash(suffix) != expected["suffix_sha256"]
                ):
                    raise ValueError(
                        "Production ticket or restored prefix differs"
                    )
                # Each request must produce its own file, including on error.
                capture.unlink(missing_ok=True)
                capture.with_suffix(".bin.json").unlink(missing_ok=True)
                case = dict(
                    index=i,
                    seed=1208,
                    request_id=expected["request_id"],
                    input_sha256=fingerprint,
                    suffix_sha256=token_hash(suffix),
                    expected=expected["initial"],
                )
                report["cases"].append(case)
                write()
                state = folder / "lane.kv"
                reply = worker.request(
                    dict(
                        id=10 + i,
                        tokens=suffix,
                        max_tokens=0,
                        verify_cap=1,
                        return_logits=True,
                        kv_in=str(root),
                        kv_out=str(state),
                        kv_dtype="f32",
                    )
                )
                case["forward"] = {
                    k: reply[k]
                    for k in (
                        "cache_before",
                        "cache_after",
                        "prefill_tokens",
                        "qwen4_m2max_embedded",
                        "qwen4_m2max_archive_hits",
                        "qwen4_m2max_archive_misses",
                    )
                }
                case["forward"]["scores"] = len(reply["prefill_logits"])
                write()
                numerical = score(reply, PREFIX, PREFIX + ROWS)
                active_archive(reply)
                case["observed"] = dict(
                    scores=numerical["scores_sha256"],
                    selected=numerical["selected"],
                    target=digest(state),
                    draft=digest(Path(str(state) + ".df2")),
                    position=reply["cache_after"],
                )
                case["matches_independent_state"] = (
                    case["observed"] == case["expected"]
                )
                write()
                if not case["matches_independent_state"]:
                    raise ValueError(
                        "Route capture changed independent target scores or target/draft state"
                    )
                counts.append(capture_files(folder, case))
                write()
        report["tensors"] = tensor_files(target, folder)
        report["geometry"] = {str(n): geometry(counts, n) for n in (2, 3, 4)}
        write()
        for order, widths in (("forward", (2, 3, 4)), ("reverse", (4, 3, 2))):
            for lanes in widths:
                series = dict(
                    order=order, lanes=lanes, outside_before=sample(), events=[]
                )
                report["series"].append(series)
                write()
                with subprocess.Popen(
                    [
                        probe,
                        folder,
                        bundle / "pipelines.metallib",
                        str(lanes),
                        order,
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                ) as proc:
                    for line in proc.stdout:
                        series["events"].append(json.loads(line))
                        write()
                    series["exit_code"] = proc.wait()
                series["outside_after"] = sample()
                write()
                if series["exit_code"]:
                    raise RuntimeError("Standalone Metal projection failed")
                series["result"] = projection_result(
                    series["events"], report["geometry"][str(lanes)][0]
                )
                write()
        report["advances"] = all(
            s["result"]["outputs_pass"] for s in report["series"]
        ) and all(
            s["result"]["advances"]
            for s in report["series"]
            if s["lanes"] in (3, 4)
        )
        write()


if __name__ == "__main__":
    main()
