"""Bound model-worker memory and sample macOS physical footprints."""

import ctypes
import functools
import os
import sys
import threading
import time

from evoninfer.http import RequestError

MIB = 1 << 20


class Usage(ctypes.Structure):
    """Darwin rusage_info_v0 from sys/resource.h."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user",
            "system",
            "idle",
            "interrupt",
            "pageins",
            "wired",
            "resident",
            "footprint",
            "started",
            "exited",
        )
    ]


@functools.lru_cache(maxsize=1)
def _reader():
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    fn = lib.proc_pid_rusage
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def usage_bytes(pid):
    """Read the charged footprint and resident pages from the same kernel sample."""
    if not pid or sys.platform != "darwin":
        return None, None
    data = Usage()
    if _reader()(pid, 0, ctypes.byref(data)) != 0:
        return None, None
    return data.footprint, data.resident


def footprint(pid):
    """Return the macOS physical footprint charged to one process."""
    return usage_bytes(pid)[0]


@functools.lru_cache(maxsize=1)
def _sysctl():
    fn = ctypes.CDLL(None).sysctlbyname
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    fn.restype = ctypes.c_int
    return fn


def pressure():
    """Read the kernel's memory pressure level without a child process."""
    if sys.platform != "darwin":
        return None
    value = ctypes.c_int()
    length = ctypes.c_size_t(ctypes.sizeof(value))
    if _sysctl()(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(value),
        ctypes.byref(length),
        None,
        0,
    ):
        return None
    return value.value


def effective_limit(requested_mib, physical):
    """Select an explicit cap or reserve 25 percent of physical RAM for the host."""
    return requested_mib * MIB if requested_mib else physical * 3 // 4


class MemoryGuard:
    """Keep the API alive while unloading an over-budget or idle native worker."""

    def __init__(self, backend, limit, idle_seconds=0):
        self.backend = backend
        self.limit = limit
        self.idle_seconds = idle_seconds
        self.peak = 0
        self.last_total = None
        self.last_reason = None
        self.last_active = time.monotonic()
        self.blocked = False
        self.weight_bytes = 0
        self.peak_resident = 0
        self.peak_footprint = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def budget_error(self):
        return RequestError(
            "Engine memory budget reached. Adjust the local engine budget in Settings and restart.",
            503,
            "memory_budget",
        )

    def check(self):
        if pressure() == 4:
            raise RequestError(
                "macOS reports critical memory pressure. Retry after memory is available.",
                503,
                "memory_pressure",
            )
        if self.blocked or (
            self.backend.native is None
            and self.weight_bytes + (footprint(os.getpid()) or 0) > self.limit
        ):
            self.last_reason = "memory_budget"
            raise self.budget_error()
        self.last_active = time.monotonic()

    def sample(self):
        transport = self.backend.native
        proc = getattr(transport, "process", None)
        pid = proc.pid if proc and proc.poll() is None else None
        count_resident = getattr(self.backend, "include_resident", False)
        if count_resident:
            host, host_rss = usage_bytes(os.getpid())
            native, worker_rss = usage_bytes(pid)
        else:
            host = footprint(os.getpid())
            native = footprint(pid)
        metal = (
            self.backend.memory.get("metal_allocated_bytes", 0) if pid else 0
        )
        if host is not None:
            self.last_total = host + max(native or 0, metal)
            if count_resident:
                # Reclaimable, clean mappings may count towards RSS without
                # being charged to phys_footprint. Budget for both measures.
                resident = (host_rss or 0) + (worker_rss or 0)
                self.peak_resident = max(self.peak_resident, resident)
                self.peak_footprint = max(self.peak_footprint, self.last_total)
                self.last_total = max(self.last_total, resident)
            self.peak = max(self.peak, self.last_total)
        return proc if pid else None

    def _watch(self):
        while not self.stop_event.wait(0.25):
            proc = self.sample()
            if not proc:
                continue
            if self.last_total is not None and self.last_total > self.limit:
                self.blocked = True
                self.last_reason = "memory_budget"
                # Only stop the captured worker; the request owner performs protocol cleanup.
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                self.backend.unload_if_idle(graceful=False)
            elif pressure() == 4 and self.backend.unload_if_idle():
                self.last_reason = "system_pressure"
            elif self.backend.active or self.backend.gate.outstanding():
                self.last_active = time.monotonic()
            elif (
                self.idle_seconds
                and time.monotonic() - self.last_active >= self.idle_seconds
            ):
                if self.backend.unload_if_idle():
                    self.last_reason = "idle_timeout"

    def snapshot(self):
        return dict(
            limit_bytes=self.limit,
            accounted_bytes=self.last_total,
            peak_bytes=self.peak,
            **(
                {
                    "peak_resident_bytes": self.peak_resident,
                    "peak_footprint_bytes": self.peak_footprint,
                }
                if getattr(self.backend, "include_resident", False)
                else {}
            ),
            blocked=self.blocked,
            last_unload=self.last_reason,
            idle_seconds=self.idle_seconds,
        )

    def close(self):
        self.stop_event.set()
        self.thread.join()
