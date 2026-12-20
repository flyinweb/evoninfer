"""Stable local startup diagnostics. Only allowlisted data may leave the app."""

import re
import time
import uuid

from evoninfer import hardware

ISSUE_URL = "https://github.com/flyinweb/evoninfer/issues/new?template=bug.yml"
TIMEOUT = 600

# Codes are part of the console and menu contract. Never recycle a number.
REASONS = {
    1: (
        "No verified startup profile",
        "Choose Prepare and start in Model setup, then review and confirm the configuration.",
    ),
    2: (
        "Model files are incomplete",
        "Review the download size and library in Model setup. Resume the download and verify the files.",
    ),
    3: (
        "Configuration needs review",
        "Check the highlighted requirements in Model setup and confirm the updated configuration.",
    ),
    4: (
        "The engine runtime is unavailable",
        "Open EvonWork from Applications. Check that the selected weights have an installed reader.",
    ),
    5: (
        "Memory limits do not fit this profile",
        "Review the engine budget, Metal limit and macOS reserve. Choose a smaller supported profile if needed.",
    ),
    6: (
        "Metal GPU not confirmed",
        "Reopen EvonWork and check Hardware. If Metal remains unavailable, review the IQ1_S CPU option.",
    ),
    7: (
        "The API port is in use",
        "Check for a running engine. Use Test running engine or select a free API port in Settings.",
    ),
    8: (
        "Critical memory pressure",
        "Close memory-intensive apps and retry when macOS memory pressure returns to normal.",
    ),
    9: (
        "Model storage is unavailable",
        "Check free space and write access for the selected model folder.",
    ),
    10: (
        "Engine exited before it was ready",
        "Check the local engine log and the selected profile. Retry from Model setup.",
    ),
    11: (
        "Server readiness timed out",
        "The server did not respond within 10 minutes. Check the local engine log before retrying.",
    ),
    12: (
        "Background server failed to start",
        "Check Login Items & Extensions and background-server.log. Stop the service before changing profiles.",
    ),
    13: (
        "Startup was interrupted",
        "Reopen Model setup to resume with verified files.",
    ),
    14: (
        "Streaming check failed",
        "Review the self-check report and retry with the recommended context and output limits.",
    ),
    15: (
        "Agent tool check failed",
        "Review the self-check report. Check the selected model and tool support before retrying.",
    ),
    16: (
        "Model preparation failed",
        "Check the model folder, connection and free space. Resume to verify the files again.",
    ),
    17: (
        "Server restart failed",
        "Refresh Settings, check active requests and verify the running profile before retrying.",
    ),
    18: (
        "Server startup failed",
        "Check Model setup and the latest self-check report. If this repeats, copy the diagnostic and report the issue.",
    ),
    19: (
        "Startup checks did not complete",
        "Open the self-check report and review the failed checks before retrying.",
    ),
    20: (
        "Setup changed or is busy",
        "Check the current setup progress. Review the updated configuration before retrying.",
    ),
    21: (
        "Local server rejected the connection",
        "Check the local endpoint and owner key in Connection. Keep keys private when reporting an issue.",
    ),
}


class Failure(ValueError):
    """Carry a reason across layers without parsing exception strings."""

    def __init__(self, reason, message=None, *, exit_code=None):
        super().__init__(message or REASONS[reason][0])
        self.reason = reason
        self.exit_code = exit_code


def code(reason):
    """Format the stable identifier shown in the console and on GitHub."""
    return f"EVON-SRV-{reason:03d}"


def diagnostic(reason, choice=None, *, exit_code=None, budget=None):
    """Build a shareable record without copying free text, logs or user paths."""
    title, action = REASONS[reason]
    host = hardware.identity()
    choice = choice or {}
    result = dict(
        code=code(reason),
        title=title,
        action=action,
        incident=uuid.uuid4().hex[:12],
        timestamp=int(time.time()),
    )
    for key, pattern in (
        ("chip", r"Apple M\d{1,2}(?: Pro| Max| Ultra)?"),
        ("os", r"macOS \d+(?:\.\d+){0,2}"),
    ):
        if re.fullmatch(pattern, str(host.get(key))):
            result[key] = host[key]
    for key, value in (
        ("gpu_cores", host.get("gpu_cores")),
        ("context", choice.get("context")),
        ("slots", choice.get("slots")),
        ("exit_code", exit_code),
    ):
        if type(value) is int:
            result[key] = value
    if type(host.get("ram_bytes")) is int:
        result["memory_gib"] = round(host["ram_bytes"] / (1 << 30), 2)
    if type(budget) is int:
        result["budget_mib"] = budget // (1 << 20)
    elif type(choice.get("total_mib")) is int and choice["total_mib"] > 0:
        result["budget_mib"] = choice["total_mib"]
    if choice.get("variant") in ("MLX Q4", "GGUF UD-IQ1_S", "GGUF UD-IQ2_XXS"):
        result["weights"] = choice["variant"]
    if type(choice.get("draft")) is bool:
        result["draft"] = choice["draft"]
    return result


def background_exited(policy):
    """A previous launchd exit does not describe a running replacement."""
    return not policy["loaded"] or (
        not policy.get("pid") and policy.get("last_exit") is not None
    )


def failure(exc, phase=None, plan=None, *, fallback=18):
    """Map a failed stage to its stable code. Never export the exception."""
    reason = {
        "Downloading": 16,
        "Verifying": 16,
        "Verified": 16,
        "Testing first response": 14,
        "Testing agent tools": 15,
        "Checking engine": 19,
        "Saving startup report": 19,
    }.get(phase, fallback)
    if isinstance(exc, Failure):
        reason = exc.reason
    elif isinstance(exc, BlockingIOError):
        reason = 20
    plan = plan or {}
    return diagnostic(
        reason,
        plan.get("choice"),
        budget=plan.get("budget"),
        exit_code=getattr(exc, "exit_code", None),
    )
