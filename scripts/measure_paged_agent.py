"""Measure the disk-backed Qwen worker with a fixed multi-step tool conversation."""

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import json
import os
import re
import runpy
import tempfile
import time
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

from evoninfer import config, hardware, memory, model_files, paged_model
from evoninfer.client import calls, tool_result, tools_for
from evoninfer.engine import gguf
from evoninfer.engine.host import close_backend
from evoninfer.instance import model_lease

GIB = 1 << 30
TOOLS = tools_for(
    [
        {
            "name": "read_ci_run",
            "description": "Get CI state and receipt for the exact run ID.",
            "parameters": {
                "type": "object",
                "properties": {"ticket": {"type": "string"}},
                "required": ["ticket"],
            },
        }
    ]
)
SYSTEM = (
    gguf.DEFAULT_SYSTEM
    + "\nThe following archived project notes are background only.\n"
    + "\n".join(
        f"Module {i} contains the offline parser and its unit tests."
        for i in range(36)
    )
)
COMMAND = gguf.worker_command
DRAFT = config.build_dir() / "iq1-lab/Qwen4-35B-A3B-DFlash2-BF16.gguf"
DRAFT_SHA = "f06ee2892f8fb7c7124eb8487c1c36a7739dce41fb295cc6e29f3fe4941b7d5b"


class PrefillTrial(paged_model.Reader):
    """Keep the explicit study sizes independent of future product defaults."""

    trace_rows = True

    def configure(self, argv):
        flags = super().configure(argv)
        flags[flags.index("--batch-size") + 1] = str(self.microbatch)
        return flags


class LaunchWorker(gguf.Worker):
    """Send advisory reads while the child loads its Metal libraries."""

    def __init__(self, binary, model, *args, **kwargs):
        super().__init__(binary, model, *args, **kwargs)
        self.launch_advice = gguf.advise_first_shard(model)


class AutoTrial(PrefillTrial):
    """Skip the advisor graph entirely when all mapped expert pages are warm."""

    check_expert_pages = "full"


class SampleTrial(AutoTrial):
    """Sample both ends and the three interior quartiles of each tensor."""

    check_expert_pages = "sample"


class RouteTrial(PrefillTrial):
    """Observe already computed Metal router IDs after logits are ready."""

    trace_selected_ids = True


class ExpertTrial(PrefillTrial):
    """Test a bounded Metal expert bank backed by mapped host experts."""

    capacity = 512

    def configure(self, argv):
        return super().configure(argv) + [
            "--cpu-moe",
            "--moe-cache-mib",
            str(self.capacity),
            "--moe-cache-cpu-share",
            "0",
        ]


class LargeBank(ExpertTrial):
    """Test whether a wider dynamic bank can exploit code locality."""

    capacity = 2048


BANKS = {
    "expert-512": ExpertTrial,
    "expert-timing": ExpertTrial,
    "expert-2048": LargeBank,
    "stats-512": ExpertTrial,
    "stats-2048": LargeBank,
}


class SingleTokenTrial(PrefillTrial):
    """Use identical token batching for the serial recurrence controls."""

    def configure(self, argv):
        flags = super().configure(argv)
        # b13104 probes sequence removal with two tokens during startup.
        # Only the compute microbatch should be limited to one token.
        flags[flags.index("--batch-size") + 1] = "128"
        flags[flags.index("--ubatch-size") + 1] = "1"
        return flags


class ShamTrial(SingleTokenTrial):
    """Replay with zero correction to check state recovery."""

    feedback = "sham"


class SerialTrial(SingleTokenTrial):
    """Feed layer 22 back into layer 12 at the same position."""

    feedback = "serial"


FEEDBACK = {
    "single": SingleTokenTrial,
    "sham": ShamTrial,
    "serial": SerialTrial,
}


@contextlib.contextmanager
def expert_stats(row, backend):
    """Replay small-batch expert routes without storing any request paths."""
    if row["arm"] != "expert-512":
        with patch.dict(os.environ, {"LLAMA_MOE_CACHE_TRACE": ""}):
            yield
            if row["arm"].startswith("stats-"):
                worker = backend.native.process
                worker.terminate()
                worker.wait(timeout=15)
        return
    helper = (
        config.build_dir() / "iq1-lab/llama-b13104/scripts/moe-cache-tune.py"
    )
    if (
        sha(helper.read_bytes())
        != "53f8ddb7b70e4d023e3f456e50d6f65c76eac0fd44934e793419b72b56a0386b"
    ):
        raise ValueError("Expected the pinned b13104 replay helper")
    replay = runpy.run_path(str(helper))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "routes"
        with patch.dict(os.environ, {"LLAMA_MOE_CACHE_TRACE": str(path)}):
            yield
        # Let llama.cpp flush the private trace before reading its final record.
        worker = backend.native.process
        worker.terminate()
        worker.wait(timeout=15)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("No Metal expert trace")
        trace = replay["read_trace"](path)
        if not trace[3]:
            raise ValueError("No Metal expert lookups")
        row["expert_cache"] = {
            "static_oracle": static_oracle(trace, replay["n_slots_of"]),
            "records": len(trace[3]),
            "layers": len({record[0] for record in trace[3]}),
            "lookup_tokens": replay["trace_tokens"](trace),
            "replayed_mib_per_lookup_token": {
                str(mib): [
                    round(value * 1024, 4)
                    for value in replay["replay"](trace, mib, 0.0, 0)
                ]
                for mib in (256, 512, 1024, 2048)
            },
        }


def static_oracle(trace, n_slots):
    """Bound static pinning using future knowledge, not an online hit rate."""
    _, top_k, groups, records = trace
    counts = Counter(
        (layer, expert) for layer, _, ids in records for expert in ids
    )
    capacity = {}
    for mib in (512, 1024, 2048):
        slots = covered = 0
        for group in groups:
            size = n_slots(group, mib, 0, top_k)
            layers = set(group.layers)
            ranked = sorted(
                (v for (layer, _), v in counts.items() if layer in layers),
                reverse=True,
            )
            slots += size
            covered += sum(ranked[:size])
        capacity[str(mib)] = dict(slots=slots, covered=covered)
    return dict(
        unique_layer_experts=len(counts),
        selections=sum(counts.values()),
        capacity=capacity,
    )


PREFILL = {
    **dict.fromkeys(BANKS, 512),
    **dict.fromkeys(FEEDBACK, 1),
    "prefill-512": 512,
    "ple-fused": 512,
    "prefix-restart": 512,
    "prefix-only": 512,
    "prefix-tail": 512,
    "prefix-lead": 512,
    "prefix-compact": 512,
    "mapped-hot": 512,
    "mapped-auto": 512,
    "mapped-sample": 512,
    "mapped-routes": 512,
    "prefill-1024": 1024,
    "lookahead": 512,
}


def sha(data):
    """Fingerprint a model input or a normalized answer."""
    return hashlib.sha256(data).hexdigest()


def command(arm, *args):
    """Change only checkpoint capacity and the declared placement options."""
    microbatch = {"wide": 256, "wider": 512, "wide-draft": 256}.get(arm)
    if microbatch:
        arm = "draft" if arm.endswith("draft") else "metal"
    argv = COMMAND(*args)
    if microbatch:
        argv[argv.index("--batch-size") + 1] = "512"
        argv[argv.index("--ubatch-size") + 1] = str(microbatch)
    if arm == "control":
        i = argv.index("--ctx-checkpoints")
        del argv[i : i + 4]
    elif arm in ("hybrid", "metal", "metal-q8", "draft"):
        argv[argv.index("--device") + 1] = "MTL0"
        argv[argv.index("--n-gpu-layers") + 1] = "999"
        if arm != "hybrid":
            argv.remove("--cpu-moe")
            argv.extend(["--flash-attn", "on"])
        if arm in ("metal-q8", "draft"):
            argv.extend(["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
        if arm == "draft":
            argv.extend(
                [
                    "--spec-type",
                    "draft-dflash2",
                    "--spec-draft-model",
                    str(DRAFT),
                    "--spec-draft-n-max",
                    "7",
                ]
            )
    return argv


def bank_counters(data):
    """Count distinct per-layer lookups, retaining no raw worker messages."""
    result = {}
    for bucket, hits, misses, cpu, mib in re.findall(
        rb"llama_moe_cache: ubatch +([<>]=?) 8: hits = (\d+), misses = (\d+) "
        rb"\((\d+) on the CPU\), hit rate = [0-9.]+%, uploaded = ([0-9.]+) MiB",
        data,
    ):
        result["small" if bucket == b"<=" else "larger"] = dict(
            hits=int(hits),
            misses=int(misses),
            cpu=int(cpu),
            uploaded_mib=float(mib),
        )
    return result


@contextlib.contextmanager
def row_stats(row):
    """Collect only aggregate row counters from the private worker's stderr."""
    totals = dict(stages=0, ids=0, unique=0, hits=0, reads=0, ns=0)
    pattern = (
        rb"evon-ple rows=(\d+) unique=(\d+) hits=(\d+) reads=(\d+) ns=(\d+)"
    )
    with tempfile.TemporaryFile() as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            log.seek(0)
            data = log.read()
            if row["arm"] in (
                "ple-fused",
                "prefix-restart",
                "prefix-only",
                "prefix-tail",
                "prefix-lead",
                "prefix-compact",
            ):
                row["metal_gate"] = b"evon-ple-gate metal=1" in data
            if row["arm"] == "prefix-compact":
                row["compact"] = dict(
                    joins=data.count(b"evon-compact join=1"),
                    reused=data.count(b"evon-compact reuse=1"),
                )
            if row["arm"].startswith("stats-"):
                row["bank"] = bank_counters(data)
            admission = re.findall(
                rb"^evon-admission warm=(\d) tensors=(\d+) us=(\d+) sample=(\d+)",
                data,
                re.MULTILINE,
            )
            if admission:
                row["admission"] = dict(
                    zip(
                        ("warm", "tensors", "us", "sample"),
                        map(int, admission[-1]),
                        strict=True,
                    )
                )
            stats = re.findall(rb"^evon-experts (.+)$", data, re.MULTILINE)
            if stats:
                row["experts"] = {
                    k.decode(): int(v)
                    for k, v in re.findall(rb"([a-z]+)=(\d+)", stats[-1])
                }
            replay = re.findall(
                rb"evon-feedback output=(\d) changed=(\d)", data
            )
            if replay:
                row["feedback"] = dict(
                    positions=len(replay),
                    outputs=sum(int(a) for a, _ in replay),
                    changed=sum(int(b) for _, b in replay),
                )
            samples = re.findall(
                rb"evon-prefetch requested=(\d+) read=(\d+) dropped=(\d+)", data
            )
            if samples:
                # Last submission snapshot excludes any reads still in flight.
                row["prefetch"] = dict(
                    zip(
                        ("requested", "read", "dropped"),
                        map(int, samples[-1]),
                        strict=True,
                    )
                )
            for match in re.finditer(pattern, data):
                totals["stages"] += 1
                for name, value in zip(
                    ("ids", "unique", "hits", "reads", "ns"),
                    match.groups(),
                    strict=True,
                ):
                    totals[name] += int(value)
            row["ple"] = totals


def trial(
    backend,
    row,
    arm,
    seed,
    extended=False,
    notes=0,
    status="passed",
    *,
    paired=False,
    code=False,
    probe=None,
    tickets=0,
):
    """Run a scoped three-turn job and an isolated-key replay."""

    def turn(label, messages, tools=None, identity="A", cap=96):
        payload = dict(
            model=config.MODEL,
            messages=messages,
            user="demo",
            max_tokens=cap,
            temperature=0,
            reasoning_effort="off",
            stream=True,
        )
        if paired and arm in ("agent-key", "anchor", *PREFILL):
            payload["prompt_cache_key"] = "ci-workspace"
        if tools:
            payload["tools"] = tools
            if notes >= 560:
                payload["max_tokens"] = 4096
                payload["nanoattention_options"] = {
                    "fit_output_to_context": True
                }
        events = []
        case = dict(
            step=label,
            key=identity,
            input_sha256=sha(json.dumps(payload, sort_keys=True).encode()),
        )
        row["calls"].append(case)

        def emit(field, text):
            events.append((field, text, time.monotonic()))

        start = time.monotonic()
        try:
            backend.guard.check()
            plan = backend.prepare_scoped(payload, identity)
            if arm == "agent-key":
                plan[0].pop("evon_agent_anchor", None)
            if arm == "control":
                plan = plan[0], None, None
            result = backend.execute(backend.stream_plan(plan, emit))
        finally:
            case["seconds"] = round(time.monotonic() - start, 5)
            backend.guard.sample()
        if (
            arm == "prefix-lead"
            and label == "lookup"
            and not (len(row["calls"]) - 1) % (3 * (tickets // 2))
        ):
            case["advised_bytes"] = backend.native.launch_advice
            if not case["advised_bytes"]:
                raise ValueError("No launch hints issued")
        if arm == "prefix-compact" and len(row["calls"]) == 1:
            case["advised_bytes"] = backend.native.launch_advice
        msg = result["choices"][0]["message"]
        usage = result["usage"]
        text = "".join(t for f, t, _ in events if f == "content")
        case.update(
            ttft=round(events[0][2] - start, 5) if events else None,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            cached=usage.get("prompt_tokens_details", {}).get(
                "cached_tokens", 0
            ),
            answer_sha256=sha(
                json.dumps(
                    [text, [(name, args) for _, name, args in calls(msg)]],
                    sort_keys=True,
                ).encode()
            ),
            stream_exact=text == (msg.get("content") or ""),
            finish=result["choices"][0]["finish_reason"],
            **result["nanoattention"],
        )
        if not case["stream_exact"]:
            raise ValueError("Incomplete stream")
        print(
            arm,
            seed,
            label,
            case["seconds"],
            case["cached"],
            case["finish"],
            flush=True,
        )
        if probe and len(row["calls"]) <= 2:
            case["file_pages_after"] = probe()
        return msg

    if tickets:
        # Start with a real cold call. Measure the entire restart, including
        # teardown and loading, without a synthetic warmup or priming call.
        row["grades"] = []
        start = time.monotonic()
        for offset in range(tickets):
            if offset == tickets // 2:
                if not backend.unload_if_idle():
                    raise ValueError("Failed to restart the worker")
            grade = {}
            row["grades"].append(grade)
            messages, receipt = run_ticket(
                turn, grade, seed + offset, notes, status
            )
        row["elapsed"] = round(time.monotonic() - start, 5)
        row["workers"] = backend.worker_starts
        check = turn("other_key", messages, TOOLS, identity="B")
        row["isolated"] = (
            row["calls"][-1]["cached"] == 0
            and check["content"].strip() == receipt
            and not check.get("tool_calls")
        )
        restart = row["calls"][3 * (tickets // 2)]["cached"]
        row["passed"] = (
            row["isolated"]
            and row["workers"] == 2
            and row["calls"][0]["cached"] == 0
            and (restart == 0 if arm == "prefill-512" else restart >= 512)
            and all(g["receipt_ok"] and g["followup_ok"] for g in row["grades"])
        )
        return
    if arm in ("prefix-restart", "prefix-only", "prefix-tail", "prefix-lead"):
        turn(
            "prime",
            [
                ticket_system(notes),
                dict(role="user", content="Reply only with the digits 42."),
            ],
            TOOLS,
            cap=16,
        )
        row["prime"] = row["calls"].pop()
        row["prefix"] = dict(backend.prefix_stats)
        if not backend.prefix_stats["writes"]:
            raise ValueError("No pre-user snapshot created")
        if not backend.unload_if_idle():
            raise ValueError("Failed to stop priming worker")
    warm = turn(
        "warmup",
        [dict(role="user", content="Reply only with the digits 42.")],
        cap=32,
    )
    row["warmup_ok"] = warm.get("content", "").strip() == "42"
    if arm in FEEDBACK and extended:
        run_ticket(turn, row, seed, 0, status, compact=True)
        row["passed"] = (
            row["warmup_ok"] and row["receipt_ok"] and row["followup_ok"]
        )
        return
    if arm in FEEDBACK:
        answer = turn(
            "state",
            [
                dict(
                    role="user",
                    content=f"x={seed}. Add 3, then subtract 1. Reply only with the final integer.",
                )
            ],
            cap=16,
        )
        row["passed"] = (
            row["warmup_ok"]
            and answer["content"].strip() == str(seed + 2)
            and row["calls"][-1]["finish"] == "stop"
        )
        return
    if code:
        run_code(turn, row, seed)
        return
    if paired:
        # A different first user message under the same long system prompt.
        # The first ticket primes the slot. Both tickets need a fresh receipt.
        first = {}
        run_ticket(turn, first, seed, notes, status)
        row["primer"] = first
    messages, receipt = run_ticket(
        turn, row, seed + 1 if paired else seed, notes, status
    )
    if paired:
        row["primer_seconds"] = round(
            sum(c["seconds"] for c in row["calls"][1:4]), 5
        )

    check = turn("other_key", messages, TOOLS, identity="B")
    row["isolated"] = (
        row["calls"][-1]["cached"] == 0
        and check["content"].strip() == receipt
        and not check.get("tool_calls")
    )
    row["job_seconds"] = round(
        sum(c["seconds"] for c in row["calls"][-4:-1]), 5
    )
    row["passed"] = all(
        row[k] for k in ("warmup_ok", "receipt_ok", "followup_ok", "isolated")
    ) and (not paired or all(first.values()))
    if extended:
        measure_report(turn, row, seed)


def run_code(turn, row, seed):
    """Grade four edits to one synthetic Python module without running output."""

    def getter(i):
        return f'def field_{i}(record):\n    return record["field_{i}"]'

    module = "\n\n".join(getter(i) for i in range(80))
    row["passed"] = row["warmup_ok"]
    for i in range(seed, seed + 4):
        answer = turn(
            f"field_{i}",
            [
                dict(
                    role="system",
                    content=gguf.DEFAULT_SYSTEM
                    + "\nContinue this Python module.\n"
                    + module,
                ),
                dict(
                    role="user",
                    content=f"Add field_{i}(record) returning record['field_{i}']. Output only the new Python definition. No explanation or fences.",
                ),
            ],
            cap=64,
        )
        case = row["calls"][-1]
        try:
            tree = ast.parse((answer.get("content") or "").strip())
            case["correct"] = (
                ast.dump(tree) == ast.dump(ast.parse(getter(i)))
                and not answer.get("tool_calls")
                and case["finish"] == "stop"
            )
        except SyntaxError:
            case["correct"] = False
        row["passed"] &= case["correct"]
    row["edit_seconds"] = round(sum(c["seconds"] for c in row["calls"][1:]), 5)


def ticket_system(notes, compact=False):
    """Build the same stable system message for priming and measured calls."""
    return dict(
        role="system",
        content=(gguf.DEFAULT_SYSTEM if compact else SYSTEM)
        + "".join(
            f"\nBuild {i}, checksum {sha(str(i).encode())[:8]}, reviewed offline."
            for i in range(notes)
        ),
    )


def run_ticket(turn, row, seed, notes, status, *, compact=False):
    """Require a fresh lookup, exact tool receipt and follow-up."""
    ticket = f"Q-{seed}"
    prompt = f'Read CI run {ticket} and report its status and receipt. Use read_ci_run. After the tool returns, reply only with JSON containing "status" and "receipt".'
    messages = [
        ticket_system(notes, compact),
        dict(role="user", content=prompt),
    ]
    first = turn("lookup", messages, TOOLS)
    batch = calls(first)
    if len(batch) != 1 or batch[0][1:] != ("read_ci_run", {"ticket": ticket}):
        raise ValueError("Wrong tool or arguments")
    expected = {"status": status, "receipt": sha(ticket.encode())[:10]}
    # The server assigns a random correlation ID. Give the synthetic
    # history a stable ID on both sides of the link, after grading the
    # actual tool name and arguments, so every arm receives identical JSON.
    if not isinstance(batch[0][0], str) or not batch[0][0]:
        raise ValueError("Missing tool call ID")
    correlation = f"call_ci_{seed}"
    entry = dict(first["tool_calls"][0], id=correlation)
    messages.extend(
        [
            dict(first, tool_calls=[entry]),
            tool_result(correlation, batch[0][1], json.dumps(expected)),
        ]
    )
    answer = turn("receipt", messages, TOOLS)
    row["receipt_ok"] = (
        not answer.get("tool_calls")
        and json.loads(answer["content"]) == expected
    )
    messages.extend(
        [
            answer,
            dict(
                role="user",
                content="Repeat only the receipt code, no other text.",
            ),
        ]
    )
    text = turn("followup", messages, TOOLS)
    row["followup_ok"] = text["content"].strip() == expected[
        "receipt"
    ] and not text.get("tool_calls")
    return messages, expected["receipt"]


def measure_report(turn, row, seed):
    """Grade an ordered report outside the ticket time."""
    # Long exact transformation, measured separately from the short CI task.
    ids = [f"build-{seed + i}" for i in range(16)]
    target = [{"build": name, "status": "passed"} for name in ids]
    report = turn(
        "report",
        [
            dict(role="system", content=SYSTEM),
            dict(
                role="user",
                content=(
                    "Create a JSON array for these passing CI builds in order. "
                    'For each build output exactly {"build":"<id>","status":"passed"} '
                    "with the actual ID. Return only JSON. IDs: "
                    + ", ".join(ids)
                ),
            ),
        ],
        cap=480,
    )
    row["report_ok"] = (
        not report.get("tool_calls")
        and row["calls"][-1]["finish"] == "stop"
        and json.loads(report["content"]) == target
    )
    row["passed"] &= row["report_ok"]


def verify_feedback(row):
    """Check that every consumed token committed exactly one replay."""
    if row["arm"] == "single":
        if "feedback" in row:
            raise ValueError("Unexpected feedback on the control")
        return
    counts = row.get("feedback", {})
    expected = sum(
        c["input_tokens"] - c["cached"] + c["output_tokens"] - 1
        for c in row["calls"]
    )
    if counts.get("positions") != expected or not counts.get("outputs"):
        raise ValueError(
            f"Missing recirculation passes, expected {expected} positions"
        )
    if counts["changed"] != (
        counts["outputs"] if row["arm"] == "serial" else 0
    ):
        raise ValueError("Unexpected replay logit change")


def check_route_parity(rows):
    """Fail closed if reusing router IDs changes any measured route or reply."""
    for seed in {row["seed"] for row in rows}:
        group = {row["arm"]: row for row in rows if row["seed"] == seed}
        if not {"mapped-routes", "mapped-hot"} <= group.keys():
            continue
        old, new = group["mapped-hot"], group["mapped-routes"]
        for key in ("steps", "lookups", "hot", "fingerprint"):
            if old["experts"][key] != new["experts"][key]:
                raise ValueError(f"Router mismatch on seed {seed} for {key}")

        def signatures(row):
            return [
                (c["input_sha256"], c["answer_sha256"], c["cached"])
                for c in row["calls"]
            ]

        for row in (old, group.get("prefill-512", old)):
            if signatures(row) != signatures(new):
                raise ValueError(f"Answer or prefix mismatch on seed {seed}")


def main():
    """Verify the shards and preserve every completed or failed arm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", default=paged_model.VARIANT)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--arms", default="control,prefix,hybrid")
    parser.add_argument("--tickets", type=int, default=0)
    parser.add_argument("--code", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--notes", type=int, default=0)
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument(
        "--fresh-maps",
        action="store_true",
        help="Use private APFS clones and report file pages per arm.",
    )
    parser.add_argument(
        "--boundary-probes",
        action="store_true",
        help="Measure file residency only before launch and after shutdown.",
    )
    args = parser.parse_args()
    if args.boundary_probes and not args.fresh_maps:
        parser.error("Boundary probes require --fresh-maps")
    arms = args.arms.split(",")
    if {"prefix-lead", "prefix-compact"}.intersection(arms) and (
        not args.tickets or not args.boundary_probes
    ):
        parser.error("Launch hints require the cold restart study")
    if args.tickets and (
        not 2 <= args.tickets <= 100
        or args.tickets % 2
        or arms
        not in (
            ["prefill-512", "prefix-only"],
            ["prefill-512", "prefix-tail"],
            ["prefix-tail", "prefix-lead"],
            ["prefill-512", "prefix-tail", "prefix-compact"],
            ["prefill-512", "prefix-only", "prefix-tail"],
        )
        or args.extended
        or args.code
    ):
        parser.error(
            "Restart study needs even ticket pairs and matched controls"
        )
    if args.fresh_maps:
        from fresh_maps import file_identity, fresh_maps, residency

    if not {a.removeprefix("rows-") for a in arms} <= {
        *PREFILL,
        "control",
        "prefix",
        "hybrid",
        "metal",
        "metal-q8",
        "draft",
        "wide",
        "wider",
        "wide-draft",
        "anchor",
        "agent-key",
        "first-turn",
        "product",
        "product-draft",
    }:
        parser.error("Unknown experiment arm")
    binary = args.reader or config.build_dir() / "llama/llama-server"
    library = args.library or model_files.locations(args.variant)[0]
    catalog = model_files.catalog()[args.variant]
    record = dict(
        variant=args.variant,
        revision=catalog["revision"],
        budget_gib=args.limit,
        files=[],
        arms=[],
    )

    def save():
        tmp = args.output.with_suffix(".part")
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        tmp.replace(args.output)

    save()
    if any(arm.endswith("draft") for arm in arms):
        with DRAFT.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != DRAFT_SHA:
            raise ValueError("Unexpected DFlash2 snapshot")
        record["draft_sha256"] = digest
    verified = {}
    for item in sorted(catalog["files"], key=lambda item: item["path"]):
        path = library / item["path"]
        if args.fresh_maps:
            verified[path] = file_identity(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            "sha256:" + digest != item["digest"]
            or path.stat().st_size != item["size"]
        ):
            raise ValueError("Unexpected GGUF snapshot")
        record["files"].append(dict(path=item["path"], sha256=digest))
        save()
    model = library / record["files"][0]["path"]
    limit = args.limit * GIB
    with (
        model_lease(config.model_path("target")),
        contextlib.ExitStack() as snapshots,
    ):
        for seed, order in [(104, arms), (209, list(reversed(arms)))]:
            for arm in order:
                if memory.pressure() in (2, 4):
                    raise RuntimeError(
                        "Memory pressure, stopped before next arm"
                    )
                row = dict(arm=arm, seed=seed, calls=[], passed=False)
                record["arms"].append(row)
                save()
                probe = None
                if args.fresh_maps:
                    copies = snapshots.enter_context(
                        fresh_maps(list(verified), verified)
                    )
                    model = copies[0]
                    probe = partial(residency, copies)
                    row["file_pages_before"] = probe()
                    save()
                    if row["file_pages_before"]["resident"]:
                        raise ValueError(
                            "Fresh mapping already contains resident pages"
                        )
                reader = None
                if arm in (
                    *PREFILL,
                    "product",
                    "product-draft",
                    "first-turn",
                    "agent-key",
                    "anchor",
                ):
                    reader = paged_model.reader(
                        hardware.identity(),
                        limit,
                        args.variant,
                        sparse=binary.with_name("evon-ple-v1").is_file(),
                        draft=DRAFT if arm == "product-draft" else None,
                    )
                    if arm in PREFILL:
                        if not reader.metal or not reader.row_mib:
                            raise ValueError(
                                "This study requires Metal and Splash"
                            )
                        shape = BANKS.get(arm, FEEDBACK.get(arm, PrefillTrial))
                        if arm == "mapped-routes":
                            shape = RouteTrial
                        if arm == "mapped-auto":
                            shape = AutoTrial
                        if arm == "mapped-sample":
                            shape = SampleTrial
                        reader = shape(
                            **(
                                dataclasses.asdict(reader)
                                | {"microbatch": PREFILL[arm]}
                            )
                        )
                        row["batch"] = reader.microbatch
                    row["kernel"] = reader.kernel
                    row["microbatch"] = reader.microbatch
                private = (
                    snapshots.enter_context(tempfile.TemporaryDirectory())
                    if arm
                    in (
                        "prefix-restart",
                        "prefix-only",
                        "prefix-tail",
                        "prefix-lead",
                        "prefix-compact",
                    )
                    else None
                )
                with patch.dict(
                    os.environ,
                    {
                        **({"EVONINFER_HOME": private} if private else {}),
                        "EVONINFER_GGUF_COMPACT": "1"
                        if arm == "prefix-compact"
                        else "0",
                        "EVONINFER_GGUF_JOIN_TAIL": "1"
                        if arm
                        in ("prefix-tail", "prefix-lead", "prefix-compact")
                        else "0",
                        "EVONINFER_GGUF_PREFIX": "1" if private else "0",
                        "EVONINFER_GGUF_FUSED_GATE": "1"
                        if arm in ("ple-fused", "prefix-restart")
                        else "0",
                        "EVONINFER_GGUF_EXPERT_MIB": "512"
                        if arm
                        in (
                            "mapped-hot",
                            "mapped-routes",
                            "mapped-auto",
                            "mapped-sample",
                        )
                        else "0",
                    },
                ):
                    backend = gguf.GgufBackend(
                        binary,
                        model,
                        dict(
                            disk_mib=512 if private else 0,
                            context=16384,
                            slots=1,
                            max_tokens=4096,
                            effort="off",
                        ),
                        limit,
                        reader=reader,
                    )
                backend.guard = memory.MemoryGuard(backend, limit)
                use_rows = arm.startswith("rows-")
                env = {
                    "EVONINFER_PLE_MIB": "64" if use_rows else "0",
                    "EVONINFER_PLE_TRACE": "1",
                    "EVONINFER_PLE_LOOKAHEAD": "1"
                    if arm == "lookahead"
                    else "0",
                }
                try:
                    with (
                        patch.dict(os.environ, env),
                        row_stats(row),
                        patch.object(gguf, "Worker", LaunchWorker)
                        if arm == "prefix-lead"
                        else contextlib.nullcontext(),
                        expert_stats(row, backend),
                        contextlib.nullcontext()
                        if reader
                        else patch.object(
                            gguf,
                            "worker_command",
                            lambda *a, arm=arm: command(
                                arm.removeprefix("rows-"), *a
                            ),
                        ),
                    ):
                        trial(
                            backend,
                            row,
                            arm,
                            seed,
                            args.extended,
                            args.notes,
                            tickets=args.tickets,
                            code=args.code,
                            probe=None if args.boundary_probes else probe,
                            paired=arm
                            in ("first-turn", "agent-key", "anchor", *PREFILL),
                        )
                    if private:
                        row["prefix"] = dict(
                            backend.prefix_stats, workers=backend.worker_starts
                        )
                        if (
                            backend.worker_starts != 2
                            or row["prefix"]["reads"] != 1
                            or row["prefix"]["failures"]
                            or row["calls"][
                                3 * (args.tickets // 2) if args.tickets else 1
                            ]["cached"]
                            < 512
                        ):
                            raise ValueError(
                                "Missing restart reuse or cache failure"
                            )
                    if row.get("metal_gate", False) != (
                        arm in ("ple-fused", "prefix-restart")
                    ):
                        raise ValueError("Unexpected Metal gate dispatch")
                    if arm == "prefix-compact" and (
                        not row["calls"][0]["advised_bytes"]
                        or not any(row["compact"].values())
                    ):
                        raise ValueError(
                            "Missing compact path or early launch hints"
                        )
                    gated = arm in ("mapped-auto", "mapped-sample")
                    if gated:
                        admission = row.get("admission", {})
                        if admission.get("sample") != int(
                            arm == "mapped-sample"
                        ):
                            raise ValueError("Wrong admission mode")
                        if not admission.get("tensors") or (
                            admission["warm"]
                            and (admission["tensors"] < 80 or "experts" in row)
                        ):
                            raise ValueError(
                                "Invalid warm admission diagnostics"
                            )
                    if arm in ("mapped-hot", "mapped-routes") or (
                        gated and not admission["warm"]
                    ):
                        stats = row.get("experts", {})
                        if not (
                            stats.get("steps")
                            and stats["lookups"] == stats["steps"] * 40 * 8
                            and stats.get("routes")
                            == int(arm == "mapped-routes")
                            and stats.get("fingerprint")
                            and stats["hot"]
                            and stats["reuse"]
                            and stats["queued"]
                            and stats["overlap"]
                            and not stats["errors"]
                        ):
                            raise ValueError(
                                "Incomplete mapped expert diagnostics"
                            )
                    if arm.startswith("stats-") and not row["bank"].get(
                        "small"
                    ):
                        raise ValueError("Missing native expert counters")
                    if arm in FEEDBACK:
                        verify_feedback(row)
                    if arm == "lookahead" and not row.get("prefetch", {}).get(
                        "read"
                    ):
                        raise ValueError("No completed read-ahead observed")
                    if (use_rows or arm in PREFILL) and not row["ple"]["hits"]:
                        raise ValueError("Missing native row cache hits")
                except Exception as exc:
                    row["passed"] = False
                    row["error"] = (
                        type(exc).__name__
                        + ": "
                        + str(exc).replace(str(library), "[snapshot]")[:180]
                    )
                    print(row["error"], flush=True)
                finally:
                    row["memory"] = backend.guard.snapshot()
                    row["passed"] &= (
                        0 < row["memory"]["peak_bytes"] <= limit
                        and not row["memory"]["blocked"]
                    )
                    close_backend(backend)
                    if probe:
                        row["file_pages_final"] = probe()
                        snapshots.close()
                    sample = hardware.sample()
                    row["system"] = {
                        k: sample.get(k)
                        for k in (
                            "pressure",
                            "swap_used_bytes",
                            "compressed_bytes",
                        )
                    }
                    save()
    if not all(r["passed"] for r in record["arms"]):
        return 1
    check_route_parity(record["arms"])
    prefill_study = any(
        arm
        in (
            "ple-fused",
            "prefix-restart",
            "prefix-only",
            "prefix-tail",
            "prefix-lead",
            "prefix-compact",
        )
        for arm in arms
    )
    if args.fresh_maps or prefill_study:
        for seed in {row["seed"] for row in record["arms"]}:
            matched = {
                tuple(
                    (
                        c["input_sha256"],
                        c["answer_sha256"],
                        None if prefill_study else c["cached"],
                    )
                    for c in row["calls"]
                )
                for row in record["arms"]
                if row["seed"] == seed
            }
            if len(matched) != 1:
                raise ValueError(
                    f"Fresh map answer or prefix mismatch on seed {seed}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
