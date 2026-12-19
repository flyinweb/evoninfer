"""AX-02/12. Admit a short-action history only under sustained CPU headroom."""

import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_mac16_short as trial
import perf_host
from check_agent_32k import require

from evoninfer import memory

CEILING = 0.60
SAMPLES = 3
SECONDS = 2


def allowed(reading, duration):
    """Treat missing counters or an incomplete window as an admission failure."""
    return bool(
        reading
        and reading["wall_s"] >= duration
        and 0 <= reading["host_busy_fraction"] <= CEILING
        and reading["pressure"] == 1
    )


def span(before):
    """Record anonymous CPU and memory state without inspecting unrelated jobs."""
    usage = perf_host.interval(before, perf_host.sample())
    return dict(usage, pressure=memory.pressure()) if usage else None


def admit(rows):
    """Never wait for a convenient sample after observing a busy interval."""
    for _ in range(SAMPLES):
        before = perf_host.sample()
        time.sleep(SECONDS)
        rows.append(span(before))
        require(
            allowed(rows[-1], SECONDS), "Insufficient CPU or memory headroom"
        )


@contextmanager
def guarded(original, driver, tier, target_only, data, **kwargs):
    """Bound each API interval separately and keep sampling outside its timer."""
    checks = data["admission"] = []
    admit(checks)
    ask = trial.warm.study.study.ask
    rejected = False

    def measured(client, body, row):
        nonlocal rejected
        require(not rejected, "Earlier resource rejection")
        rejected = True
        if row.get("step", "primer") in ("primer", "action"):
            row["before"] = []
            admit(row["before"])
        require(memory.pressure() == 1, "Pressure before API request")
        start = perf_host.sample()
        try:
            text, parts = ask(client, body, row)
            row.update(text=text, parts=parts)
        finally:
            row["host"] = span(start)
        require(
            allowed(row["host"], row["wall_s"]),
            "Resource ceiling during API request",
        )
        rejected = False
        return text, parts

    with (
        original(driver, tier, target_only, data, **kwargs) as client,
        patch.object(trial.warm.study.study, "ask", measured),
    ):
        yield client
        require(not rejected, "Incomplete or busy measurement")


if __name__ == "__main__":
    stable = trial.warm.stable
    with patch.object(
        trial.warm, "stable", lambda *a, **kw: guarded(stable, *a, **kw)
    ):
        trial.run(Path(sys.argv[1]))
