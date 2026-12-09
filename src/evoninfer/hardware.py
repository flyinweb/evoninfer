"""Read real host and native GPU counters without privileged helpers."""

import os
import platform
import re
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path


def _read(args):
    try:
        return subprocess.run(
            args, capture_output=True, text=True, timeout=3, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def os_build():
    """Read the macOS build used for Metal archive compatibility."""
    return (
        _read(["/usr/sbin/sysctl", "-n", "kern.osversion"])
        if sys.platform == "darwin"
        else ""
    )


@lru_cache(maxsize=1)
def identity():
    """Return stable identifiers; serial numbers and user identifiers are omitted."""
    chip = platform.processor() or platform.machine()
    gpu_cores = None
    ram = None
    if sys.platform == "darwin":
        chip = (
            _read(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
            or chip
        )
        total = _read(["/usr/sbin/sysctl", "-n", "hw.memsize"])
        ram = int(total) if total.isdecimal() else None
        import json

        try:
            gpu = json.loads(
                _read(
                    ["/usr/sbin/system_profiler", "-json", "SPDisplaysDataType"]
                )
            )["SPDisplaysDataType"][0]
            gpu_cores = int(gpu["sppci_cores"])
        except (ValueError, KeyError, IndexError, TypeError):
            pass
    else:
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    return {
        "chip": chip,
        "os": ("macOS " + platform.mac_ver()[0])
        if sys.platform == "darwin"
        else platform.system() + " " + platform.release(),
        "arch": platform.machine(),
        "cpu_cores": os.cpu_count(),
        "gpu_cores": gpu_cores,
        "ram_bytes": ram,
    }


def sample():
    """Return a timestamped snapshot. Unavailable counters remain absent."""
    result = dict(identity(), sampled_at=int(time.time() * 1000))
    if sys.platform == "darwin":
        values = _read(["/usr/bin/vm_stat"])
        match = re.search(r"page size of (\d+) bytes", values)
        if match:
            page = int(match[1])
            counters = {
                k: int(n) * page
                for k, n in re.findall(r"^([^:\n]+):\s*(\d+)\.", values, re.M)
            }
            for key, field in [
                ("Pages free", "free_bytes"),
                ("Pages active", "active_bytes"),
                ("Pages wired down", "wired_bytes"),
                ("Pages occupied by compressor", "compressed_bytes"),
                ("Pages inactive", "inactive_bytes"),
            ]:
                if key in counters:
                    result[field] = counters[key]
        pressure = _read(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"]
        )
        result["pressure"] = {
            "1": "Normal",
            "2": "Warning",
            "4": "Critical",
        }.get(pressure, "Unavailable")
        graphics = _read(
            ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-a"]
        )
        if graphics:
            import plistlib

            try:
                for device in plistlib.loads(graphics.encode()):
                    used = device.get("PerformanceStatistics", {}).get(
                        "In use system memory"
                    )
                    if type(used) is int:
                        result["gpu_system_in_use_bytes"] = used
                        break
            except (ValueError, TypeError, plistlib.InvalidFileException):
                pass
        swap = _read(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
        match = re.search(r"used\s*=\s*([\d.]+)([KMG])", swap)
        if match:
            result["swap_used_bytes"] = int(
                float(match[1]) * 1024 ** ("KMG".index(match[2]) + 1)
            )
    result["disk_free_bytes"] = shutil.disk_usage(Path.home()).free
    return result
