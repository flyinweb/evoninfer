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

    def __init__(
        self, backend, limit, idle_seconds=0, *, startup_cache_bytes=0
    ):
        self.backend = backend
        self.limit = limit
        self.idle_seconds = idle_seconds
        self.peak = 0
        self.last_total = None
        self.last_reason = None
        self.last_active = time.monotonic()
        self.blocked = False
        self.weight_bytes = 0
        self.startup_cache_bytes = startup_cache_bytes
        self.last_budget_check = None
        self._sample_lock = threading.Lock()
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
        if self.blocked:
            raise self.budget_error()
        if getattr(self.backend, "include_resident", False):
            self._check_paged()
        elif (
            self.backend.native is None
            and self.weight_bytes + (footprint(os.getpid()) or 0) > self.limit
        ):
            self.last_reason = "memory_budget"
            raise self.budget_error()
        self.last_active = time.monotonic()

    def _check_paged(self):
        """Recheck one serial permit, including work queued before a launch."""
        proc, total = self._sample()
        # Cold launch maps the first shard and any draft. The separate PLE
        # reservation includes reader scratch and lookahead. Once live, use
        # the worker's measured charge, including retained state, exactly once.
        reserve = 0 if proc else self.weight_bytes + self.startup_cache_bytes
        self.last_budget_check = dict(
            phase="resident" if proc else "cold",
            measured_bytes=total,
            startup_bytes=reserve,
        )
        if total is None and sys.platform == "darwin":
            raise RequestError(
                "Could not measure engine memory. Retry after the worker settles.",
                503,
                "memory_unavailable",
            )
        if self.blocked:
            raise self.budget_error()
        needed = (total or 0) + reserve
        if needed > self.limit:
            phase = "The active engine" if proc else "Starting the engine"
            raise RequestError(
                f"{phase} requires at least {(needed + MIB - 1) // MIB:,} MiB "
                f"with a {self.limit // MIB:,} MiB limit. "
                "Free memory and retry, or review the engine budget in Settings.",
                503,
                "memory_budget",
            )

    def sample(self):
        """Return the observed live worker, preserving the diagnostic API."""
        return self._sample()[0]

    def _sample(self):
        # The watcher and request thread can sample different workers. Keep
        # each decision paired with its own PID and charge, including failures.
        with self._sample_lock:
            transport = self.backend.native
            proc = getattr(transport, "process", None)
            pid = proc.pid if proc and proc.poll() is None else None
            resident = None
            if getattr(self.backend, "include_resident", False):
                host, host_rss = usage_bytes(os.getpid())
                native, worker_rss = usage_bytes(pid) if pid else (0, 0)
                if None in (host, host_rss, native, worker_rss):
                    self.last_total = None
                    return proc if pid else None, None
                resident = host_rss + worker_rss
            else:
                host = footprint(os.getpid())
                native = footprint(pid)
            metal = (
                self.backend.memory.get("metal_allocated_bytes", 0)
                if pid
                else 0
            )
            total = None
            if host is not None:
                total = host + max(native or 0, metal)
                if resident is not None:
                    # Clean mappings may be resident without a footprint charge.
                    self.peak_resident = max(self.peak_resident, resident)
                    self.peak_footprint = max(self.peak_footprint, total)
                    total = max(total, resident)
                self.peak = max(self.peak, total)
            self.last_total = total
            return proc if pid else None, total

    def _watch(self):
        while not self.stop_event.wait(0.25):
            proc, total = self._sample()
            if not proc:
                continue
            if total is not None and total > self.limit:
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
                    "last_budget_check": self.last_budget_check,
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
