"""Bound short request intervals with the per-processor Mach CPU tick array."""

import ctypes as c
import os
import sys
import time

from perf_host import Reading, interval

__all__ = ["interval", "sample"]


def totals(ticks, processors):
    """Keep natural_t wrap semantics when adding the four states across cores."""
    if processors < 1 or len(ticks) != 4 * processors:
        raise ValueError("Incomplete processor counters")
    return tuple(sum(ticks[i::4]) % (1 << 32) for i in range(4))


def sample():
    """Read once without polling, waiting or substituting an idle sample."""
    if sys.platform != "darwin":
        return None
    lib = c.CDLL("/usr/lib/libSystem.B.dylib")
    task = c.c_uint32.in_dll(lib, "mach_task_self_")
    host = lib.mach_host_self()
    info = c.POINTER(c.c_uint32)()
    n, count = c.c_uint32(), c.c_uint32()
    try:
        status = lib.host_processor_info(
            host, 2, c.byref(n), c.byref(info), c.byref(count)
        )
        if status or not info:
            return None
        stamp = time.monotonic()
        if not 0 < n.value <= 1024 or count.value != 4 * n.value:
            return None
        ticks = totals(info[: count.value], n.value)
        usage = os.times()
        return Reading(
            stamp, ticks, usage.children_user + usage.children_system
        )
    finally:
        if info:
            lib.mach_vm_deallocate(
                task,
                c.cast(info, c.c_void_p),
                c.c_uint64(count.value * c.sizeof(c.c_uint32)),
            )
        lib.mach_port_deallocate(task, host)
