"""Local, evidence-gated configuration selection for setup-managed engines."""

import functools
import hashlib
import json
import math
import statistics
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from evoninfer import (
    config,
    datasets,
    hardware,
    memory,
    model_files,
    paged_model,
    preferences,
)
from evoninfer.connection import Connection

SUITES = ("agent-tools", "long-iteration", "gsm8k")
KEY = "adaptive_policy"
DEFAULT = dict(enabled=False, suite=SUITES[0], epoch="")


def configure(store, action):
    """Change local observation policy without changing a running engine."""
    policy = store.setting(KEY, DEFAULT).copy()
    if action in ("enable", "freeze"):
        policy["enabled"] = action == "enable"
    elif action == "reset":
        policy.update(enabled=False, epoch=uuid.uuid4().hex)
    elif action in SUITES:
        policy["suite"] = action
    else:
        raise ValueError("Unknown learning policy")
    store.set(KEY, policy)


def _hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()


@functools.lru_cache(maxsize=64)
def _file_digest(path, stamp):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build_id():
    """Invalidate comparisons on engine, model lock or evaluator changes."""
    frozen = getattr(sys, "frozen", False)
    root = config.desktop_engine() / "libexec" if frozen else config.build_dir()
    paths = [
        root / name
        for name in (
            "native/bin/nano",
            "fusion/release/libnano_inferd_core.dylib",
        )
    ]
    reader = config.paged_dir(root)
    paths.extend(
        [
            reader / "llama-server",
            *sorted(reader.glob("evon-*-v1")),
            *sorted(reader.glob("*.so")),
            *sorted(reader.glob("*.dylib")),
        ]
    )
    paths.extend(
        [Path(sys.executable)]
        if frozen
        else sorted(Path(__file__).parent.glob("*.py"))
        + sorted(Path(__file__).parent.glob("engine/*.py"))
    )
    hashes = []
    for path in paths:
        if path.is_file():
            stat = path.stat()
            hashes.append(
                (
                    path.name,
                    _file_digest(
                        path, (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                    ),
                )
            )
    return _hash(
        [hashes, model_files.catalog(), config.mac_catalog(), config.MODEL]
    )


def safe_build_id():
    """Keep managed startup available when a build cannot be fingerprinted."""
    try:
        return build_id()
    except OSError:
        return None


def calibrate(store, connection, runner, suite):
    """Run one complete read-only, built-in suite on the verified local engine."""
    if suite not in SUITES:
        raise ValueError("Select a built-in calibration suite.")
    data = datasets.get(store, suite)
    probe = dict(
        dataset=suite,
        effort="off",
        total=len(data["cases"]),
        digest=datasets.checksum(data),
    )
    if not observe(store, connection, probe):
        raise ValueError(
            "Enable tuning, check memory pressure and use Prepare and start to verify this Mac's current engine."
        )
    return runner.start(suite, effort="off", connection=connection)


def _scope(store, host, choice, policy):
    keys = ("os", "arch", "chip", "gpu_cores", "ram_bytes", "cpu_cores")
    settings = store.setting("engine_preferences", {})
    return _hash(
        [
            policy["epoch"],
            build_id(),
            {k: host.get(k) for k in keys},
            settings,
            {
                k: choice.get(k, "")
                for k in (
                    "context",
                    "slots",
                    "total_mib",
                    "workload",
                    "library",
                )
            },
        ]
    )


def _recipe(choice):
    return {
        k: choice[k]
        for k in (
            "variant",
            "draft",
            "kernel",
            "agent_profile",
            "prefix_first_tokens",
            "prompt_batch",
        )
        if k in choice
    }


def _mlx(profile, facts, prefix):
    base = dict(
        variant=profile["variant"],
        draft=profile["draft"],
        kernel="auto",
        agent_profile="default",
    )
    yield base
    yield dict(base, prefix_first_tokens=512 if prefix != 512 else 2048)
    if base["draft"]:
        yield dict(base, draft=False)
        yield dict(base, agent_profile="throughput")


def _paged(profile, facts, prefix):
    base = dict(
        variant=profile["variant"],
        draft=False,
        kernel="auto",
        agent_profile="default",
    )
    yield base
    if facts["paged_metal"] and facts["sparse_rows"]:
        yield dict(base, prompt_batch=128)
    if base["variant"] == paged_model.BALANCED:
        yield dict(base, draft=True)
        yield dict(base, variant=paged_model.VARIANT)
    elif facts["paged_metal"]:
        yield dict(base, kernel="cpu")


# Providers propose reviewed fields only. Setup revalidates every resulting plan.
PROVIDERS = {
    "MLX Q4": _mlx,
    paged_model.VARIANT: _paged,
    paged_model.BALANCED: _paged,
}


def observe(store, connection, run):
    """Bind both ends of a complete local suite to one verified engine."""
    try:
        policy = store.setting(KEY, DEFAULT)
        if (
            not policy["enabled"]
            or run["dataset"] != policy["suite"]
            or run["effort"] != "off"
        ):
            return None
        saved = store.setting("setup_last_ready", {}) or {}
        url = connection[0]
        parsed = urlsplit(url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or url != saved.get("endpoint")
            or url
            != store.setting(
                "local_endpoint", f"http://127.0.0.1:{config.API_PORT}/v1"
            )
            or saved.get("settings_revision")
            != preferences.read(store)["revision"]
            or saved.get("build_id") != build_id()
            or memory.pressure() != 1
        ):
            return None
        suite = datasets.get(store, policy["suite"])
        if run["digest"] != datasets.checksum(suite) or run["total"] != len(
            suite["cases"]
        ):
            return None
        if store.setting("adaptive_live_failure", False):
            return None
        runtime = saved["result"].get("runtime_id")
        if not runtime:
            return None
        info = Connection(*connection).request("/nano/diagnostics", timeout=3)
        if (
            info.get("runtime_id") != runtime
            or info.get("model") != config.MODEL
        ):
            return None
        choice = saved["choice"]
        return dict(
            scope=_scope(store, hardware.identity(), choice, policy),
            recipe=_recipe(choice),
            instance=_hash(runtime),
        )
    except Exception:
        # A missing probe must never interrupt an evaluation or earn evidence.
        return None


def _stats(runs, suite, scope, recipe):
    case_ids = [c["id"] for c in suite["cases"]]
    digest = datasets.checksum(suite)
    samples = {}
    for run in runs:
        tag = run.get("tuning", {})
        if (
            tag.get("scope") != scope
            or tag.get("recipe") != recipe
            or run["digest"] != digest
            or run["status"] != "complete"
            or run["effort"] != "off"
            or run["id"] in samples
            or [case["id"] for case in run["cases"]] != case_ids
        ):
            continue
        times = [case["elapsed_ms"] for case in run["cases"]]
        if not all(case["passed"] for case in run["cases"]) or not all(
            math.isfinite(t) and t > 0 for t in times
        ):
            break
        samples[run["id"]] = times
        if len(samples) == 2:
            break
    if len(samples) < 2:
        return dict(repeats=len(samples))
    pool = sorted(t for times in samples.values() for t in times)
    return dict(
        repeats=2,
        median_ms=statistics.median(map(sum, samples.values())),
        p95_ms=pool[math.ceil(0.95 * len(pool)) - 1],
        runs=list(samples),
    )


def advise(store, conn, facts, plan):
    """Rank eligible profiles, holding workload and operator limits constant."""
    from evoninfer import setup_plan

    policy = store.setting(KEY, DEFAULT)
    response = dict(
        enabled=policy["enabled"],
        suite=policy["suite"],
        options=[],
        winner=None,
    )
    if store.setting("adaptive_live_failure", False):
        return dict(
            response,
            reason="The last live self-check failed. Verify a healthy engine before tuning.",
        )
    profile = plan["suggested"]["hardware_profile"]
    if (
        not profile
        or profile["variant"] not in PROVIDERS
        or facts["pressure"] != "Normal"
    ):
        return dict(
            response,
            reason="No eligible hardware profile at the current limits and memory pressure.",
        )
    choice = dict(plan["choice"], intent="serve")
    choice.pop("prefix_first_tokens", None)
    choice.pop("prompt_batch", None)
    provider = PROVIDERS[profile["variant"]]
    prefix = preferences.read(store)["profile"]["prefix_first_tokens"]
    suite = datasets.get(store, policy["suite"])
    runs = store.rows("runs") if policy["enabled"] else []
    if runs and not safe_build_id():
        return dict(
            response,
            reason="Cannot identify this engine build. Keep the hardware baseline.",
        )
    scope = _scope(store, facts["host"], choice, policy) if runs else None
    for index, recipe in enumerate(provider(profile, facts, prefix)):
        try:
            candidate = setup_plan.review(store, conn, choice | recipe, facts)
        except ValueError:
            if index == 0:
                break
            continue
        if candidate["admission_blocks"]:
            if index == 0:
                break
            continue
        stats = _stats(runs, suite, scope, recipe)
        response["options"].append(dict(recipe=recipe, **stats))
    options = response["options"]
    if not options:
        return dict(
            response,
            reason="Review memory, context, storage and runtime compatibility first.",
        )
    if not policy["enabled"]:
        return dict(
            response,
            reason="Manual selection. No evaluations are used for tuning.",
        )
    control = options[0]
    if control["repeats"] == 2:
        winners = [
            i
            for i, item in enumerate(options[1:], 1)
            if item["repeats"] == 2
            and item["median_ms"] <= 0.95 * control["median_ms"]
            and item["p95_ms"] <= control["p95_ms"]
        ]
        if winners:
            response["winner"] = min(
                winners, key=lambda i: options[i]["median_ms"]
            )
            return dict(
                response,
                reason="Two clean runs per profile, at least 5% lower median total case time and no higher P95.",
            )
    return dict(
        response,
        reason="Keep the hardware baseline until a candidate passes the speed and quality checks.",
    )
