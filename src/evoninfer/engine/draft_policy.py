"""Bound wasted draft work between requests without replacing the worker."""

from dataclasses import dataclass

from evoninfer import memory


@dataclass
class DraftPolicy:
    """Keep only counters for one resident conversation and workload type."""

    poor_runs: int = 0
    cooldown: int = 0

    def select(self, plan):
        options = plan.get("decode_options") or {}
        if any(
            k in options for k in ("verify_cap", "lookup_width", "hint_width")
        ):
            return plan, "explicit-or-tool"
        if memory.pressure() in (2, 4):
            reason = "memory-pressure"
        elif self.cooldown:
            reason = "low-acceptance"
        else:
            return plan, "adaptive"
        # The native verifier still commits one exact target token per step.
        return dict(plan, decode_options=dict(options, verify_cap=1)), reason

    def observe(self, reason, stats):
        if reason == "low-acceptance":
            self.cooldown -= 1
            return
        if reason != "adaptive" or stats.get("native_attempts", 1) != 1:
            return
        proposed = stats.get("speculative_proposed", 0)
        accepted = stats.get("speculative_accepted", 0)
        verify = stats.get("verify_gpu_seconds", 0)
        wall = stats.get("decode_seconds", 0)
        if proposed < 32 or not (0 < verify and 0 < wall):
            return
        # Conservative heuristic, not a speedup estimate. GPU stages can
        # overlap, so never sum draft and verification times.
        poor = accepted * 4 < proposed and verify >= wall * 0.5
        self.poor_runs = self.poor_runs + 1 if poor else 0
        if self.poor_runs >= 2:
            self.cooldown = 2
            self.poor_runs = 0
