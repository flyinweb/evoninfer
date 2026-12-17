"""Validate the operator's local engine profile and apply launch overrides."""

import json
import os

from evoninfer import config, hardware, mac_profiles

DEFAULTS = {
    "port": config.API_PORT,
    "context": config.CONTEXT,
    "max_tokens": config.MAX_OUTPUT,
    "slots": 8,
    "effort": "low",
    "hot_mib": 0,
    "disk_mib": 12288,
    "prefix_first_tokens": 2048,
    "metal_limit_mib": 0,
    "total_mib": 0,
    "idle_seconds": 900,
}
ENV = {
    "hot_mib": "NANO_PREFIX_HOT_MIB",
    "disk_mib": "NANO_PREFIX_DISK_MIB",
    "prefix_first_tokens": "NANO_PREFIX_FIRST_TOKENS",
    "metal_limit_mib": "EVONINFER_METAL_LIMIT_MIB",
}
BOUNDS = {
    "port": (1, 65535),
    "context": (128, 1048576),
    "max_tokens": (1, 1048575),
    "slots": (1, 8),
    "hot_mib": (0, 65536),
    "disk_mib": (0, 65536),
    "metal_limit_mib": (0, 1048576),
    "total_mib": (0, 1048576),
    "idle_seconds": (0, 86400),
}


def validate(profile):
    """Return a complete profile after checking types and model constraints."""
    if not isinstance(profile, dict) or profile.keys() != DEFAULTS.keys():
        raise ValueError("Expected a complete local engine profile")
    for name, (low, high) in BOUNDS.items():
        value = profile[name]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(
                f"{name} must be an integer between {low} and {high}"
            )
    if profile["max_tokens"] >= profile["context"]:
        raise ValueError(
            "Maximum output must be smaller than the context window"
        )
    if profile["effort"] not in ("off", "low", "high", "xhigh"):
        raise ValueError("Choose a supported reasoning effort")
    if type(profile["prefix_first_tokens"]) is not int or profile[
        "prefix_first_tokens"
    ] not in (256, 512, 1024, 2048):
        raise ValueError("Choose a supported prefix checkpoint")
    return dict(profile)


def defaults(saved=None):
    """Leave room for the Standard agent on Macs with sufficient memory."""
    saved = saved or {}
    host = hardware.identity()
    physical = host.get("ram_bytes") or 0
    budget = min(
        physical,
        (saved.get("total_mib") or 0) * 2**20 or physical * 3 // 4,
        (saved.get("metal_limit_mib") or 0) * 2**20 or physical,
    )
    context = config.CONTEXT
    if host.get("arch") == "arm64" and host.get("os", "").startswith("macOS "):
        context = mac_profiles.default_context(physical, budget)
        # Match a fresh agent setup and bare serve. Saved choices overlay this.
        return DEFAULTS | {"context": context, "slots": 1}
    return DEFAULTS.copy()


def read(store):
    """Read the desired next-start profile and its optimistic concurrency version."""
    value = store.setting("engine_preferences", {})
    saved = value.get("profile", {})
    revision = value.get("revision", 0)
    profile = defaults(saved) | saved
    ready = store.setting("setup_last_ready", {}) or {}
    if ready.get("settings_revision") == revision:
        # The setup wizard supplied these launch settings explicitly. Show the
        # values that actually passed until the operator saves a new profile.
        choice = ready["choice"]
        profile.update(
            {key: choice[key] for key in ("context", "slots", "total_mib")}
        )
        profile["max_tokens"] = min(
            profile["max_tokens"], profile["context"] - 1
        )
    return {
        "revision": revision,
        "profile": validate(profile),
    }


def save(store, value):
    """Commit a complete validated profile unless another client saved first."""
    profile = validate(value.get("profile"))
    revision = value.get("revision")
    if type(revision) is not int or revision < 0:
        raise ValueError("A settings revision is required")
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT value FROM settings WHERE key='engine_preferences'"
        ).fetchone()
        current = json.loads(row[0])["revision"] if row else 0
        if current != revision:
            raise ValueError(
                "Settings changed in another window. Reload Settings and try again."
            )
        data = {"profile": profile, "revision": current + 1}
        db.execute(
            "INSERT OR REPLACE INTO settings VALUES (?,?)",
            ("engine_preferences", json.dumps(data)),
        )
    return data


def launch(store, args):
    """Resolve explicit CLI flags, environment and saved settings before loading."""
    profile = read(store)["profile"]
    for name, variable in ENV.items():
        if variable in os.environ:
            profile[name] = int(os.environ[variable])
    for name in DEFAULTS:
        flag = getattr(args, name, None)
        if flag is not None:
            profile[name] = flag
    saved = store.setting("engine_preferences", {}).get("profile", {})
    if "context" not in saved and getattr(args, "context", None) is None:
        profile["context"] = defaults(profile)["context"]
    validate(profile)
    apply_environment(profile)
    return profile


def apply_environment(profile):
    """Set worker limits from a validated profile for a start or restart."""
    for name, variable in ENV.items():
        if name == "hot_mib" and profile[name] == 0:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = str(profile[name])
