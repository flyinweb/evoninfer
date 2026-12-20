"""Bound the measurement interval with anonymous system-wide CPU counters."""

import ctypes
import os
import sys
import time
from typing import NamedTuple


class Reading(NamedTuple):
    """One monotonic timestamp, host tick counters and cumulative child CPU time."""

    at: float
    ticks: tuple[int, ...]
    children: float


def sample():
    """Read HOST_CPU_LOAD_INFO on macOS without polling or listing processes."""
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        # mach/host_info.h and mach/machine.h define four natural_t counters.
        ticks = (ctypes.c_uint32 * 4)()
        size = ctypes.c_uint32(len(ticks))
        task = ctypes.c_uint32.in_dll(lib, "mach_task_self_")
        host = lib.mach_host_self()
        try:
            status = lib.host_statistics(host, 3, ticks, ctypes.byref(size))
        finally:
            lib.mach_port_deallocate(task, host)
        if status or size.value != len(ticks):
            return None
        usage = os.times()
        return Reading(
            time.monotonic(),
            tuple(ticks),
            usage.children_user + usage.children_system,
        )
    except (AttributeError, ValueError, OSError):
        return None


def interval(start, end):
    """Report host busyness and child CPU separately. Neither measures GPU load."""
    if start is None or end is None or end.at <= start.at:
        return None
    ticks = [
        (b - a) % (1 << 32) for a, b in zip(start.ticks, end.ticks, strict=True)
    ]
    total = sum(ticks)
    if not total or end.children < start.children:
        return None
    seconds = end.at - start.at
    return dict(
        wall_s=seconds,
        host_busy_fraction=1 - ticks[2] / total,
        child_cpu_s=end.children - start.children,
    )
