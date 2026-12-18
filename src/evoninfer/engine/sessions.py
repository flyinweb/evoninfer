"""Keep independent conversational caches resident while serializing requests on one GPU."""

import hashlib
import json
import os
import threading
from collections import OrderedDict

from evoninfer import telemetry
from evoninfer.engine import json_output
from evoninfer.engine.draft_policy import DraftPolicy


def conversation_key(payload):
    """Scope resident slots to the caller and first conversation turn."""
    if not isinstance(payload, dict) or not isinstance(
        payload.get("messages"), list
    ):
        return None
    prefix = []
    for message in payload["messages"]:
        if not isinstance(message, dict):
            return None
        prefix.append(message)
        if message.get("role") == "user":
            break
    raw = json.dumps(
        [payload.get("user"), prefix],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(raw).digest()


class ConversationPool:
    """Route conversations to resident slots in a shared Metal process."""

    def __init__(
        self, factory, count, *args, native_factory=None, fused=False, **kwargs
    ):
        self.native_factory = native_factory
        self.native = None
        self.starts = 0
        self.warmed_worker = None
        self.adaptive_draft = False
        self.draft_policies = {}
        self.slots = []
        for index in range(count):
            settings = dict(kwargs)
            if self.native_factory:
                settings["worker_factory"] = lambda command, timeout, i=index: (
                    SlotView(self, i, command, timeout)
                )
            self.slots.append(factory(*args, **settings))
        self.context = self.slots[0].context
        self.fused = fused
        self.prefix_cache = os.environ.get("NANO_PREFIX_CACHE") == "1" and fused
        self.prefix_plan = {}
        self.prefix_marker = None
        self.semantic_checkpoints = (
            os.environ.get("EVONINFER_SEMANTIC_PREFIX") == "1"
        )
        self.memory = {}
        self.slot_cost = 0
        if fused:
            from evoninfer.engine.admission import FusedGate

            self.gate = FusedGate(15)
        else:
            self.gate = AdmissionGate(count)
        self.owners = OrderedDict()
        self.awaiting_tools = set()
        self.parked_records = OrderedDict()
        self.named_owners = set()
        self.current = None
        self.metrics = []

    @property
    def worker_starts(self):
        return (
            self.starts
            if self.native_factory
            else sum(s.worker_starts for s in self.slots)
        )

    @property
    def failures(self):
        return sum(s.failures for s in self.slots)

    @property
    def active(self):
        return any(s.active for s in self.slots)

    def prepare(self, payload):
        key = conversation_key(payload)
        if key in self.owners:
            index = self.owners[key]
            self.owners.move_to_end(key)
        else:
            can_grow = len(self.owners) < len(self.slots)
            if (
                can_grow
                and self.fused
                and self.memory
                and len(self.owners) >= self.memory["resident_slots"]
            ):
                if "can_grow_slots" in self.memory:
                    can_grow = self.memory["can_grow_slots"]
                else:
                    can_grow = self.gate.api.nano_slot_fits(
                        self.memory["metal_recommended_bytes"],
                        self.memory["metal_allocated_bytes"],
                        self.slot_cost,
                    )
                if (
                    self.memory.get("inferd_core_linked")
                    and "resident_permits" in self.memory
                    and not self.awaiting_tools
                    and not payload.get("user")
                    and self.gate.outstanding() <= 1
                ):
                    # A completed serial task needs no additional resident sequence.
                    can_grow = False
            if can_grow or not self.owners:
                index = len(self.owners)
            else:
                evicted = next(iter(self.owners))
                if (
                    self.memory.get("inferd_core_linked")
                    and "resident_permits" in self.memory
                ):
                    evicted = next(
                        (
                            k
                            for k, i in self.owners.items()
                            if i not in self.awaiting_tools
                        ),
                        evicted,
                    )
                index = self.owners.pop(evicted)
                self.draft_policies.pop(index, None)
                slot = self.slots[index]
                if (
                    self.fused
                    and evicted in self.named_owners
                    and index in self.awaiting_tools
                    and slot.records
                ):
                    self.parked_records[evicted] = list(slot.records[-8:])
                    if len(self.parked_records) > 16:
                        self.parked_records.popitem(last=False)
                self.named_owners.discard(evicted)
                self.awaiting_tools.discard(index)
                slot.needs_reset = True
                slot.cached_ids = []
                slot.records.clear()
            self.owners[key] = index
            if key in self.parked_records:
                self.slots[index].records = self.parked_records.pop(key)
        if isinstance(payload, dict) and payload.get("user"):
            self.named_owners.add(key)
        self.current = self.slots[index]
        plan = self.current.prepare(payload)
        if self.prefix_cache:
            self.prefix_plan[index] = (0, "", 0)
            ids = plan["ids"]
            if plan["reset"] and len(ids) > 1 and not plan.get("images"):
                scope = hashlib.sha256(
                    json.dumps(payload.get("user"), sort_keys=True).encode()
                ).hexdigest()
                if self.prefix_marker is None:
                    self.prefix_marker = self.current.tokenizer.encode(
                        "<|im_start|>user\n", add_special_tokens=False
                    )
                marker = self.prefix_marker
                first_role = next(
                    (
                        m.get("role")
                        for m in payload["messages"]
                        if m.get("role") not in ("system", "developer")
                    ),
                    None,
                )
                # Only the rendered instructions before the first user turn can
                # be a cross-conversation checkpoint for anonymous clients.
                boundary = 0
                if first_role == "user" and marker:
                    boundary = next(
                        (
                            i
                            for i, token in enumerate(ids)
                            if token == marker[0]
                            and ids[i : i + len(marker)] == marker
                        ),
                        0,
                    )
                limit = len(ids) - 1 if payload.get("user") else boundary
                checkpoint = boundary
                if (
                    self.semantic_checkpoints
                    and not json_output.greedy_tool_document(payload)
                ):
                    checkpoint = 0
                self.prefix_plan[index] = (limit, scope, checkpoint)
        return index, plan

    def observe_native(self, result):
        if not self.fused or "metal_allocated_bytes" not in result:
            return
        memory = {
            k: result[k]
            for k in (
                "resident_slots",
                "metal_allocated_bytes",
                "metal_recommended_bytes",
                "shared_arena_bytes",
            )
        }
        for k in (
            "supports_prefix_boundary",
            "static_prefix_reused",
            "prefix_storage_bytes",
            "inferd_core_linked",
            "prefix_budget_skips",
            "prefix_evictions",
            "prefix_budget_bytes",
            "can_grow_slots",
            "resident_permits",
            "shared_ring_workspace_bytes",
            "parked_ring_bytes",
            "prefix_disk_bytes",
            "prefix_disk_limit",
            "prefix_disk_tokens",
            "prefix_disk_reads",
            "prefix_disk_read_bytes",
            "prefix_disk_writes",
            "prefix_disk_failures",
        ):
            if k in result:
                memory[k] = result[k]
        if not self.memory:
            self.slot_cost = result["kv_allocated_bytes"] + (3 << 29)
        elif memory["resident_slots"] > self.memory["resident_slots"]:
            delta = (
                memory["metal_allocated_bytes"]
                - self.memory["metal_allocated_bytes"]
            )
            self.slot_cost = max(self.slot_cost, delta)
        self.memory = memory

    def stream_plan(self, request, emit):
        """Attach a request-scoped output callback to the selected slot."""
        index, plan = request
        return index, dict(plan, emit_delta=emit)

    def execute(self, request):
        index, plan = request
        measurement = telemetry.ACTIVE.get()
        if measurement is not None:
            measurement.slot = index
        slot = self.slots[index]
        policy = None
        if self.adaptive_draft:
            policies = self.draft_policies.setdefault(index, {})
            policy = policies.setdefault(bool(plan.get("tools")), DraftPolicy())
            plan, reason = policy.select(plan)
        result = slot.execute(plan)
        if policy is not None:
            stats = result["nanoattention"]
            policy.observe(reason, stats)
            stats["draft_policy"] = reason
        if result["choices"][0]["message"].get("tool_calls"):
            self.awaiting_tools.add(index)
        else:
            self.awaiting_tools.discard(index)
        result["nanoattention"]["session_slot"] = index
        if self.fused:
            result["nanoattention"].update(self.gate.statistics())
        result["nanoattention"].update(self.memory)
        cached = self.memory.get("static_prefix_reused", 0)
        if cached:
            result["nanoattention"]["new_prefill_tokens"] -= cached
            result["nanoattention"]["reused_prefix_tokens"] += cached
            result["usage"]["prompt_tokens_details"]["cached_tokens"] += cached
        self.metrics.append(
            {
                **slot.metrics[-1],
                **result["nanoattention"],
                "worker_starts": self.worker_starts,
            }
        )
        self.metrics = self.metrics[-256:]
        return result

    def abort(self):
        if self.current is not None:
            self.current.abort()

    def close(self):
        for slot in self.slots:
            slot.close()

    def unload_if_idle(self, graceful=True):
        """Release the native process only while admission is quiescent."""
        with self.gate.condition:
            if self.gate.busy or self.gate.issued != self.gate.serving:
                return False
            if self.native is not None:
                self.release_native(self.native, graceful=graceful)
            self.owners.clear()
            self.prefix_plan.clear()
            self.current = None
            return True

    def release_native(self, transport, graceful):
        if self.native is not transport:
            return
        self.native = None
        self.warmed_worker = None
        self.memory = {}
        self.slot_cost = 0
        self.draft_policies.clear()
        self.awaiting_tools.clear()
        self.parked_records.clear()
        self.named_owners.clear()
        for slot in self.slots:
            slot.epoch += 1
            slot.worker = None
            slot.needs_reset = True
            slot.cached_ids = []
            slot.records.clear()
        transport.close(graceful=graceful)


class SlotView:
    """Address one conversation in a shared native process."""

    def __init__(self, pool, index, command, timeout):
        self.pool = pool
        self.index = index
        self.command = command
        self.timeout = timeout
        self.transport = None

    def __enter__(self):
        if self.pool.native is None:
            self.pool.native = self.pool.native_factory(
                self.command, timeout=self.timeout
            ).__enter__()
            self.pool.starts += 1
        self.transport = self.pool.native
        return self

    def request(self, payload, *, on_token=None):
        if self.transport is not self.pool.native:
            raise RuntimeError("Native conversation expired")
        payload = dict(payload, slot=self.index)
        if (
            self.pool.prefix_cache
            and payload.get("reset")
            and payload.get("id") != 0
        ):
            count, scope, boundary = self.pool.prefix_plan.get(
                self.index, (0, "", 0)
            )
            # A large prompt can span native frames. Keep at least one live
            # token for the logits row, including on the first frame.
            count = min(count, len(payload["tokens"]) - 1)
            if count > 0:
                payload.update(static_prefix=count, prefix_scope=scope)
                if (
                    self.pool.semantic_checkpoints
                    and self.pool.memory.get("supports_prefix_boundary")
                    and 0 < boundary <= count
                ):
                    payload["prefix_boundary"] = boundary
        result = (
            self.transport.request(payload, on_token=on_token)
            if on_token is not None
            else self.transport.request(payload)
        )
        self.pool.observe_native(result)
        return result

    def close(self, graceful=True):
        if self.transport is not None:
            self.pool.release_native(self.transport, graceful)


class AdmissionGate:
    """Keep one active GPU job and at most one admitted caller per resident slot."""

    def __init__(self, capacity):
        self.admitted = threading.BoundedSemaphore(capacity)
        self.gpu = threading.Lock()

    def acquire(self, blocking=False):
        if not self.admitted.acquire(blocking=blocking):
            return False
        self.gpu.acquire()
        return True

    def release(self):
        self.gpu.release()
        self.admitted.release()
