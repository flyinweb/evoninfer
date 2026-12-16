"""Compare the two native Q4 Mac budgets on fixed single-client agent work."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from measure_paged_agent import trial

from evoninfer import cli, config, hardware, memory, model_files, preferences
from evoninfer.engine.host import close_backend
from evoninfer.instance import model_lease
from evoninfer.streaming import GenerationFrames


class FramedBackend:
    """Exercise the same final-tail reconciliation as the native chat API."""

    def __init__(self, backend):
        self.backend = backend
        self.guard = backend.guard

    def prepare_scoped(self, payload, identity):
        # Native sessions use the user field for isolation. Assign distinct
        # synthetic users, not provider application keys.
        return self.backend.prepare(
            dict(payload, user="tier-" + identity)
        ), payload

    def stream_plan(self, prepared, emit):
        return *prepared, emit

    def execute(self, plan):
        request, payload, emit = plan
        frames = GenerationFrames("/v1/chat/completions", payload, False)
        tools = []

        def deliver(items):
            for frame in items:
                if frame.startswith(b"data: [DONE]"):
                    continue
                for choice in json.loads(frame[5:])["choices"]:
                    delta = choice["delta"]
                    for key in ("content", "reasoning_content"):
                        if delta.get(key):
                            emit(key, delta[key])
                    for call in delta.get("tool_calls", []):
                        tools.append(
                            {k: v for k, v in call.items() if k != "index"}
                        )

        deliver(frames.start())
        result = self.backend.execute(
            self.backend.stream_plan(
                request, lambda field, text: deliver(frames.delta(field, text))
            )
        )
        deliver(frames.finish(result))
        if tools != (result["choices"][0]["message"].get("tool_calls") or []):
            raise ValueError("Incomplete tool stream")
        return result


def fingerprint(role):
    """Verify exact target, draft and tokenizer inputs without recording paths."""
    root = config.model_path(role)
    files = model_files.catalog()["MLX Q4" if role == "target" else "DFlash2"]
    for info in files["files"]:
        path = root / info["path"]
        model_files.verify_file(path, info, lambda: None)
    return hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()
    ).hexdigest()


def run(row, tier, candidate, seed, state, standard_cache=False):
    """Run the product worker with its real Metal limit and admission library."""
    draft = tier == 96 or candidate
    throughput = candidate and not standard_cache
    limit = tier * 768
    profile = dict(
        preferences.DEFAULTS,
        context=32768 if tier == 64 else 65536,
        slots=1,
        total_mib=limit,
        effort="off",
        hot_mib=(1024 if tier == 64 else 12288) if candidate else 0,
        prefix_first_tokens=512 if candidate else 2048,
    )
    row.update(profile=profile, draft=draft)
    os.environ["EVONINFER_BUILD"] = str(Path(".build/portable").resolve())
    os.environ["EVONINFER_HOME"] = state
    os.environ["HOME"] = state
    os.environ["NANO_PREFIX_CACHE_DIR"] = str(Path(state) / "prefix")
    preferences.apply_environment(profile)
    for flag in (
        "EVONINFER_SEMANTIC_PREFIX",
        "EVONINFER_CONTINUATION_REPAIR",
        "EVONINFER_REQUEST_PROPOSALS",
    ):
        os.environ[flag] = "1" if throughput else "0"
    os.environ["NANO_DFLASH_FIRST_TOOL_EXACT"] = "1"
    args = SimpleNamespace(
        no_draft=not draft,
        qwen4_m2max_bundle=None,
        agent_profile="throughput" if throughput else "default",
    )
    backend = cli._build_backend(args, profile)
    try:
        trial(
            FramedBackend(backend),
            row,
            row["arm"],
            seed,
            extended=True,
            notes=96 if standard_cache else 0,
        )
    finally:
        row["memory"] = backend.guard.snapshot()
        row["passed"] &= (
            0 < row["memory"]["peak_bytes"] <= (limit << 20)
            and not row["memory"]["blocked"]
        )
        close_backend(backend)


def main():
    """Hold the model lease while crossing over the two profiles on each tier."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--standard-cache", action="store_true")
    args = parser.parse_args()
    report = dict(arms=[], models={})

    def save():
        tmp = args.output.with_suffix(".part")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(args.output)

    save()
    paths = {role: str(config.model_path(role)) for role in ("target", "draft")}
    with model_lease(config.model_path("target")):
        for role in paths:
            report["models"][role] = fingerprint(role)
            save()
        for tier in (64, 96):
            for seed, order in ((104, (False, True)), (209, (True, False))):
                for candidate in order:
                    if memory.pressure() in (2, 4):
                        raise RuntimeError(
                            "Stopped before new arm under memory pressure"
                        )
                    variant = "cache" if args.standard_cache else "agent"
                    name = f"{tier}-" + (variant if candidate else "stock")
                    row = dict(arm=name, seed=seed, calls=[], passed=False)
                    report["arms"].append(row)
                    save()
                    with (
                        tempfile.TemporaryDirectory() as home,
                        patch.dict(
                            os.environ,
                            {
                                "NANO_TARGET_DIR": paths["target"],
                                "NANO_DRAFT_DIR": paths["draft"],
                            },
                        ),
                    ):
                        try:
                            run(
                                row,
                                tier,
                                candidate,
                                seed,
                                home,
                                args.standard_cache,
                            )
                        except Exception as exc:
                            row["passed"] = False
                            detail = str(exc).replace(home, "[state]")
                            for path in paths.values():
                                detail = detail.replace(path, "[weights]")
                            row["error"] = (
                                type(exc).__name__ + ": " + detail[:180]
                            )
                            print(name, row["error"], flush=True)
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
    return int(not all(r["passed"] for r in report["arms"]))


if __name__ == "__main__":
    raise SystemExit(main())
