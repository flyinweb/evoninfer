"""Grade Qwen4 Mac profiles on identical tool, report and arithmetic fixtures."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from measure_mac_agent_tiers import FramedBackend, fingerprint
from measure_paged_agent import sha, trial

from evoninfer import (
    cli,
    config,
    hardware,
    mac_profiles,
    memory,
    model_files,
    paged_model,
    preferences,
)
from evoninfer.engine.host import close_backend
from evoninfer.instance import model_lease

PROFILES = {
    "q4": (64, "MLX Q4", False, 32768),
    "iq1": (16, paged_model.VARIANT, False, 16384),
    "iq2": (32, paged_model.BALANCED, False, 16384),
    "q4-draft": (96, "MLX Q4", True, 65536),
}
DATA = config.DATA / "datasets"


def grade_math(engine, example, row):
    """Require the exact final numeric value and complete streamed text."""
    payload = dict(
        model=config.MODEL,
        messages=[
            dict(
                role="system",
                content="Solve the problem briefly. End your reply with #### followed by only the final number.",
            ),
            dict(role="user", content=example["prompt"]),
        ],
        temperature=0,
        reasoning_effort="off",
        stream=True,
        user="demo",
        max_tokens=384,
    )
    deltas = []
    row.update(
        input_sha256=sha(json.dumps(payload, sort_keys=True).encode()),
        expected=example["expected"],
    )
    start = time.monotonic()
    engine.guard.check()
    request = engine.prepare_scoped(payload, "A")
    result = engine.execute(
        engine.stream_plan(
            request, lambda k, v: deltas.append(v) if k == "content" else None
        )
    )
    message = result["choices"][0]["message"]
    content = message.get("content") or ""
    match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)\s*$", content)
    value = match[1].replace(",", "") if match else None
    row.update(
        seconds=round(time.monotonic() - start, 5),
        answer_sha256=sha(content.encode()),
        observed=value,
        output_tokens=result["usage"]["completion_tokens"],
        passed=(
            value == row["expected"]
            and not message.get("tool_calls")
            and result["choices"][0]["finish_reason"] == "stop"
            and content == "".join(deltas)
        ),
    )


def verify(name):
    """Verify every file and return a digest of its complete model manifest."""
    if name in ("target", "draft"):
        return fingerprint(name)
    entry = model_files.catalog()[name]
    folder = model_files.locations(name)[0]
    for info in entry["files"]:
        model_files.verify_file(folder / info["path"], info, lambda: None)
    return hashlib.sha256(
        json.dumps(entry, sort_keys=True).encode()
    ).hexdigest()


def run(profile, arm, save, paths, suite=None, *, configuration=None):
    """Exercise one verified snapshot under a fresh isolated engine home."""
    tier, variant, draft, context = configuration or PROFILES[profile]
    paged = variant != "MLX Q4"
    limit = tier * 768
    settings = dict(
        preferences.DEFAULTS,
        context=context,
        slots=1,
        total_mib=limit,
        effort="off",
    )
    preferences.apply_environment(settings)
    args = SimpleNamespace(
        gguf=paths[variant] if paged else None,
        gguf_variant=variant if paged else None,
        gguf_cpu=False,
        gguf_draft=None,
        no_draft=not draft,
        agent_profile="default",
        qwen4_m2max_bundle=None,
    )
    arm.update(
        tier=tier,
        budget_mib=limit,
        variant=variant,
        context=context,
        draft=draft,
        cases=[],
        math=[],
    )
    backend = cli._build_backend(args, settings)
    engine = backend if paged else FramedBackend(backend)
    arm["kernel"] = backend.profile["kernel"]
    try:
        if suite is not None:
            suite(engine, arm, save)
            return
        for example in json.loads((DATA / "agent-tools.json").read_text())[
            "cases"
        ]:
            row = dict(
                id=example["id"],
                ticket=example["ticket"],
                status=example["status"],
                calls=[],
                passed=False,
            )
            arm["cases"].append(row)
            try:
                trial(
                    engine,
                    row,
                    profile,
                    int(example["ticket"][2:]),
                    extended=True,
                    status=example["status"],
                )
            except Exception as exc:
                row["error"] = type(exc).__name__
            print(
                profile,
                example["id"],
                row["passed"],
                row.get("error", ""),
                flush=True,
            )
            save()
        for example in json.loads((DATA / "gsm8k.json").read_text())["cases"]:
            row = dict(id=example["id"], passed=False)
            arm["math"].append(row)
            try:
                grade_math(engine, example, row)
            except Exception as exc:
                row["error"] = type(exc).__name__
            print(
                profile,
                example["id"],
                row["passed"],
                row.get("observed"),
                flush=True,
            )
            save()
    finally:
        arm["memory"] = backend.guard.snapshot()
        close_backend(backend)
        save()


def device_plan(host):
    """Choose only the local Mac's default profile, never the reference sweep."""
    physical = host.get("ram_bytes") or 0
    if not paged_model.metal_available(host) or physical % (1 << 30):
        raise ValueError(
            "This study requires a physical Apple silicon Mac with a detected GPU."
        )
    plan = mac_profiles.recommend(
        host, physical * 3 // 4, native=True, paged=True, sparse=True
    )
    if not plan or not plan["device"]["listed"]:
        raise ValueError(
            "No reviewed profile for this chip and memory combination."
        )
    return {
        plan["id"]: (
            physical >> 30,
            plan["variant"],
            plan["draft"],
            plan["context"],
        )
    }


def _models(profiles):
    for _, variant, draft, _ in profiles.values():
        yield "target" if variant == "MLX Q4" else variant
        if draft:
            yield "draft"


def _conditions():
    sample = hardware.sample()
    return {
        k: sample.get(k)
        for k in (
            "sampled_at",
            "swap_used_bytes",
            "pressure",
            "compressed_bytes",
        )
    }


def _workers(profile, build):
    if profile.startswith("iq"):
        folder = build / "llama"
        required = [
            folder / "llama-server",
            folder / "evon-ple-v1",
            folder / "libggml-metal.so",
        ]
        required += sorted(folder.glob("*.dylib")) + sorted(
            folder.glob("libggml-cpu-*.so")
        )
    else:
        required = [
            build / "native/bin/nano",
            build / "fusion/release/libnano_inferd_core.dylib",
        ]
    return {
        str(p.relative_to(build)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in required
    }


def main(suite=None):
    """Serialize configurations, preserve failures and never repurpose the user's state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--this-mac",
        action="store_true",
        help="Run only this Mac's recommended profile.",
    )
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Print the local plan without opening any weights.",
    )
    parser.add_argument(
        "--build",
        type=Path,
        help="Use a prepared libexec directory with --this-mac.",
    )
    args = parser.parse_args()
    host = hardware.identity()
    if args.describe:
        print(json.dumps(dict(host=host, profiles=device_plan(host)), indent=2))
        return
    if not args.output or args.output.exists():
        parser.error("Choose a new case ledger path.")
    if args.build and not args.this_mac:
        parser.error("A custom build requires --this-mac.")
    if not args.this_mac and (
        host["chip"],
        host["ram_bytes"],
        host["gpu_cores"],
    ) != ("Apple M2 Max", 96 << 30, 38):
        parser.error(
            "The reference sweep requires the 96 GiB, 38-core M2 Max. Use --this-mac."
        )
    profiles = device_plan(host) if args.this_mac else PROFILES
    target, draft = (
        str(config.model_path(role)) for role in ("target", "draft")
    )
    report = dict(
        schema=1,
        host=host,
        models={},
        profiles={},
        mode="physical" if args.this_mac else "reference-sweep",
        os_build=hardware.os_build(),
    )

    def save():
        part = args.output.with_suffix(".part")
        part.write_text(json.dumps(report, indent=2) + "\n")
        part.replace(args.output)

    save()
    paths = {
        variant: model_files.locations(variant)[0]
        for variant in _models(profiles)
        if variant in paged_model.MINIMUM
    }
    with model_lease(Path(target)):
        for model in dict.fromkeys(_models(profiles)):
            report["models"][model] = verify(model)
            save()
        for profile, configuration in profiles.items():
            if memory.pressure() in (2, 4):
                raise RuntimeError(
                    "Unsafe memory pressure for the next profile"
                )
            arm = {}
            report["profiles"][profile] = arm
            build = (
                ".build/reader-auto/libexec"
                if profile.startswith("iq")
                else ".build/portable"
            )
            build = args.build or Path(build)
            arm.update(workers=_workers(profile, build), before=_conditions())
            save()
            with (
                tempfile.TemporaryDirectory() as home,
                patch.dict(
                    os.environ,
                    {
                        "NANO_TARGET_DIR": target,
                        "NANO_DRAFT_DIR": draft,
                        "EVONINFER_BUILD": str(Path(build).resolve()),
                        "EVONINFER_HOME": home,
                        "NANO_PREFIX_CACHE_DIR": str(Path(home) / "prefix"),
                        "EVONINFER_SEMANTIC_PREFIX": "0",
                        "EVONINFER_CONTINUATION_REPAIR": "0",
                        "EVONINFER_REQUEST_PROPOSALS": "0",
                        "NANO_DFLASH_FIRST_TOOL_EXACT": "1",
                    },
                ),
            ):
                try:
                    run(
                        profile,
                        arm,
                        save,
                        paths,
                        suite,
                        configuration=configuration,
                    )
                finally:
                    arm["after"] = _conditions()
                    save()


if __name__ == "__main__":
    main()
