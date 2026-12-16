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


def run(profile, arm, save, paths, suite=None):
    """Exercise one verified snapshot under a fresh isolated engine home."""
    tier, variant, draft, context = PROFILES[profile]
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


def main(suite=None):
    """Serialize configurations, preserve failures and never repurpose the user's state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    target, draft = (
        str(config.model_path(role)) for role in ("target", "draft")
    )
    report = dict(schema=1, host=hardware.identity(), models={}, profiles={})

    def save():
        part = args.output.with_suffix(".part")
        part.write_text(json.dumps(report, indent=2) + "\n")
        part.replace(args.output)

    save()
    paths = {
        variant: model_files.locations(variant)[0]
        for variant in paged_model.MINIMUM
    }
    with model_lease(Path(target)):
        for model in (
            "target",
            "draft",
            paged_model.VARIANT,
            paged_model.BALANCED,
        ):
            report["models"][model] = verify(model)
            save()
        for profile in PROFILES:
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
                run(profile, arm, save, paths, suite)


if __name__ == "__main__":
    main()
