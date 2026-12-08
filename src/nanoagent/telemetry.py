"""Record one redacted, atomic performance sample per authorized API call."""

import math
import time
import uuid

from nanoagent.store import now_ms

GAUGES = set(
    """metal_allocated_bytes metal_recommended_bytes resident_slots admission_capacity
kv_allocated_bytes kv_valid_bytes prefix_storage_bytes prefix_budget_bytes prefix_disk_bytes
prefix_disk_limit parked_ring_bytes shared_arena_bytes shared_ring_workspace_bytes""".split()
)
COUNTERS = set(
    """reused_prefix_tokens new_prefill_tokens prefill_seconds decode_seconds
speculative_batches speculative_proposed speculative_accepted draft_gpu_seconds verify_gpu_seconds
hint_rounds hint_accepted lookup_rounds lookup_accepted static_prefix_reused prefix_disk_tokens
prefix_disk_reads prefix_disk_read_bytes prefix_disk_writes prefix_disk_failures prefix_evictions
json_repair tool_repair json_fence_removed native_attempts numerical_retries failed_attempt_ms prefix_budget_skips admission_peak admission_rejected session_slot effective_max_tokens cache_after""".split()
)


class Measurement:
    """Measure request phases on a monotonic clock; absent counters stay absent."""

    def __init__(self, route):
        self.start = time.perf_counter()
        self.data = {
            "id": "req_" + uuid.uuid4().hex,
            "time": now_ms(),
            "route": route,
            "native": {},
        }
        self.enabled = False

    def ms(self):
        return round((time.perf_counter() - self.start) * 1000, 3)

    def attach(self, result):
        self.data["native"] = {
            key: value
            for key, value in result.get("nanoattention", {}).items()
            if key in GAUGES | COUNTERS
            and type(value) in (int, float)
            and math.isfinite(value)
        }
        usage = result.get("usage", {})
        self.data["input_tokens"] = usage.get("prompt_tokens", 0)
        self.data["output_tokens"] = usage.get("completion_tokens", 0)
        self.data["finish"] = result["choices"][0]["finish_reason"]
        seconds = self.data["native"].get("decode_seconds")
        if seconds and seconds > 0:
            self.data["decode_tps"] = round(
                self.data["output_tokens"] / seconds, 2
            )

    def finish(self, store, status):
        self.data.update(status=status, total_ms=self.ms())
        gauges = {k: v for k, v in self.data["native"].items() if k in GAUGES}
        if gauges:
            store.set("native", dict(gauges, sampled_at=now_ms()))
        if self.enabled:
            store.record("traces", self.data)
