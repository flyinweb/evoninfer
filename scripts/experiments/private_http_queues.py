"""Opt-in four-lane HTTP adapter for the M2 Max text-service experiment."""

import os
import socket
import subprocess
import threading
from collections import OrderedDict
from contextlib import ExitStack, suppress
from functools import partial
from types import SimpleNamespace

from evoninfer.engine import backend, sessions


class Admission:
    """Keep each live conversation on one lane, with at most 16 callers admitted."""

    def __init__(self, pools, capacity=16):
        self.pools = pools
        self.capacity = capacity
        self.condition = threading.Condition()
        self.routes = OrderedDict()
        self.busy = set()
        self.last_use = [0] * len(pools)
        self.ticket = self.count = self.peak = self.rejected = 0
        self.stopping = False
        self.local = threading.local()

    def available(self, key):
        if key in self.routes:
            lane = self.routes[key]
            return None if lane in self.busy else lane
        return min(
            (i for i in range(len(self.pools)) if i not in self.busy),
            key=lambda i: (
                bool(self.pools[i].awaiting_tools),
                self.last_use[i],
            ),
            default=None,
        )

    def acquire_for(self, payload):
        key = sessions.conversation_key(payload)
        with self.condition:
            if self.stopping or self.count >= self.capacity:
                self.rejected += 1
                return False
            self.count += 1
            self.peak = max(self.count, self.peak)
            while not self.stopping:
                lane = self.available(key)
                if lane is None:
                    self.condition.wait()
                    continue
                self.ticket += 1
                self.last_use[lane] = self.ticket
                self.routes[key] = lane
                self.routes.move_to_end(key)
                if len(self.routes) > 32:
                    for old, i in self.routes.items():
                        if i not in self.busy and old != key:
                            del self.routes[old]
                            break
                self.busy.add(lane)
                self.local.lane = lane
                return True
            self.count -= 1
            self.condition.notify_all()
            return False

    def release(self):
        with self.condition:
            self.busy.remove(self.local.lane)
            del self.local.lane
            self.count -= 1
            self.condition.notify_all()

    def shutdown(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()

    def wait_idle(self, timeout):
        with self.condition:
            return self.condition.wait_for(lambda: not self.count, timeout)

    def pause_if_idle(self):
        with self.condition:
            if self.stopping or self.count:
                return False
            self.stopping = True
            return True

    def resume(self):
        with self.condition:
            self.stopping = False
            self.condition.notify_all()

    def outstanding(self):
        with self.condition:
            return self.count

    def statistics(self):
        with self.condition:
            return dict(
                admission_capacity=self.capacity,
                admission_peak=self.peak,
                admission_rejected=self.rejected,
            )


class Owner:
    """Pass four connected descriptors to one child and reap it on shutdown."""

    def __init__(self):
        self.lock = threading.Lock()
        self.warm_lock = threading.Lock()
        self.warmed_process = None
        self.prefix_boundary_supported = False
        self.process = None
        self.channels = []
        self.resources = ExitStack()
        self.starts = 0

    def channel(self, index, command):
        with self.lock:
            if self.process is None:
                with ExitStack() as resources, ExitStack() as inherited:
                    child_fds = []
                    channels = []
                    for _ in range(4):
                        parent, child = socket.socketpair()
                        resources.enter_context(parent)
                        inherited.enter_context(child)
                        if hasattr(socket, "SO_NOSIGPIPE"):
                            child.setsockopt(
                                socket.SOL_SOCKET, socket.SO_NOSIGPIPE, 1
                            )
                        child_fds.append(child.fileno())
                        channels.append(
                            (
                                parent,
                                resources.enter_context(
                                    parent.makefile("w", encoding="utf8")
                                ),
                                resources.enter_context(
                                    parent.makefile("r", encoding="utf8")
                                ),
                            )
                        )
                    self.process = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        pass_fds=child_fds,
                        env={
                            **os.environ,
                            "EVON_M2_HTTP_FDS": ",".join(map(str, child_fds)),
                        },
                    )
                    self.channels = channels
                    self.resources = resources.pop_all()
                    self.starts += 1
            if self.process.poll() is not None:
                raise RuntimeError("The shared Metal worker exited")
            sock, writer, reader = self.channels[index]
            return sock, SimpleNamespace(
                pid=self.process.pid,
                poll=self.process.poll,
                stdin=writer,
                stdout=reader,
            )

    def close(self, graceful):
        with self.lock:
            if self.process is None:
                return
            for sock, _, _ in self.channels:
                with suppress(OSError):
                    sock.shutdown(
                        socket.SHUT_WR if graceful else socket.SHUT_RDWR
                    )
            proc = self.process
            try:
                if graceful:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            finally:
                self.resources.close()
                self.channels = []
                self.process = None
                self.warmed_process = None
                self.prefix_boundary_supported = False


class LaneSession(backend.LoggedSession):
    """Use the ordinary native JSONL parser and streaming checks on a private socket."""

    def __init__(self, owner, lane, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner, self.lane = owner, lane
        self.socket = None
        self.prefix_pool = None

    def __enter__(self):
        self.socket, self.process = self.owner.channel(self.lane, self.command)
        return self

    def request(self, payload, *, on_token=None):
        if (
            self.prefix_pool is not None
            and self.owner.prefix_boundary_supported
            and self.prefix_pool.semantic_checkpoints
            and payload.get("static_prefix")
            and not payload.get("prefix_boundary")
        ):
            # Use the owning slot's plan. Only the protocol capability is shared.
            _, _, boundary = self.prefix_pool.prefix_plan[payload["slot"]]
            if 0 < boundary <= payload["static_prefix"]:
                payload = dict(payload, prefix_boundary=boundary)
        result = super().request(payload, on_token=on_token)
        if result["id"] != payload["id"]:
            raise RuntimeError("Native reply has the wrong request ID")
        if (payload["tokens"] or payload["max_tokens"]) and result.get(
            "http_queue_lane"
        ) != self.lane:
            raise RuntimeError("Native reply has the wrong lane")
        return result

    def close(self, graceful=False):
        if not graceful and self.socket is not None:
            with suppress(OSError):
                self.socket.shutdown(socket.SHUT_RDWR)
        self.process = self.socket = None


SerialPool = sessions.ConversationPool


class OwnerWarmBackend(backend.LocalBackend):
    """Warm an actual child once and propagate only its protocol capability."""

    def _warm(self):
        view = self.worker
        transport = view.transport
        owner = transport.owner
        with owner.warm_lock:
            if owner.warmed_process is not owner.process:
                super()._warm()
                owner.prefix_boundary_supported = bool(
                    view.pool.memory.get("supports_prefix_boundary")
                )
                owner.warmed_process = owner.process
            transport.prefix_pool = view.pool
            view.pool.warmed_worker = transport


class ParallelPool:
    """Use the normal tokenizer, KV ownership and tool records inside each lane."""

    def __init__(
        self, factory, count, *args, native_factory=None, fused=False, **kwargs
    ):
        if (
            not fused
            or count != 8
            or native_factory is not backend.LoggedSession
        ):
            raise ValueError(
                "The HTTP lane study needs eight text slots and the fused backend"
            )
        self.owner = Owner()
        self.pools = [
            SerialPool(
                factory,
                2,
                *args,
                native_factory=partial(LaneSession, self.owner, i),
                fused=True,
                **kwargs,
            )
            for i in range(4)
        ]
        self.gate = Admission(self.pools)
        self.context = self.pools[0].context

    @property
    def native(self):
        return self.owner if self.owner.process is not None else None

    @property
    def active(self):
        return any(p.active for p in self.pools)

    @property
    def worker_starts(self):
        return self.owner.starts

    @property
    def failures(self):
        return sum(p.failures for p in self.pools)

    @property
    def memory(self):
        return max(
            self.pools, key=lambda p: p.memory.get("metal_allocated_bytes", 0)
        ).memory

    @property
    def metrics(self):
        return [entry for pool in self.pools for entry in pool.metrics]

    def prepare(self, payload):
        lane = self.gate.local.lane
        return lane, self.pools[lane].prepare(payload)

    def stream_plan(self, request, emit):
        lane, plan = request
        return lane, self.pools[lane].stream_plan(plan, emit)

    def execute(self, request):
        lane, plan = request
        result = self.pools[lane].execute(plan)
        result["nanoattention"].update(
            self.gate.statistics(), http_queue_lane=lane
        )
        return result

    def abort(self):
        lane = getattr(self.gate.local, "lane", None)
        if lane is not None:
            self.pools[lane].abort()
        else:
            self.owner.close(graceful=False)

    def unload_if_idle(self, graceful=True):
        with self.gate.condition:
            if self.gate.count:
                return False
            for pool in self.pools:
                pool.unload_if_idle(graceful=graceful)
            self.owner.close(graceful)
            self.gate.routes.clear()
            return True

    def close(self):
        for pool in self.pools:
            pool.close()
        self.owner.close(graceful=not self.active)


def install(*, owner_warmup=False):
    """Select the experimental adapter only in this research server process."""
    sessions.ConversationPool = ParallelPool
    if owner_warmup:
        backend.LocalBackend = OwnerWarmBackend
