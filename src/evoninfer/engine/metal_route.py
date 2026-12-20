"""Calibrate the staged IQ1 Metal reader before any worker or prefix is used."""

import dataclasses
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

from evoninfer import config, memory
from evoninfer import paged_model as pm
from evoninfer.engine import providers

MARKER = "evon-adaptive-mma-v1"
# Old checkpoints may have vector state filed under the calibration vote.
CACHE_NAMESPACE = "adaptive-mma-v2"
SHADER = "23ef0cc23d95b1a15f03da95bf4af248497cbcd0054cb9856fd68dd8174c5a9e"
ASSETS = (
    "evon-metal-check",
    "evon-vector.metal",
    "evon-matrix.metal",
    "libggml-metal.so",
    "llama-server",
)
ORDER = (1, 8) + (1, 8, 8, 1) * 3
ORIGINAL = providers.PAGED


def _require(condition):
    if not condition:
        raise ValueError("Invalid Metal calibration evidence")


def _verify(folder):
    marker = folder / MARKER
    _require(not marker.is_symlink() and marker.stat().st_size < 4096)
    manifest = json.loads(marker.read_bytes())
    _require(
        manifest["shader"] == SHADER and set(manifest["assets"]) == set(ASSETS)
    )
    for name in ASSETS:
        path = folder / name
        _require(path.is_file() and not path.is_symlink())
        with path.open("rb") as stream:
            _require(
                hashlib.file_digest(stream, "sha256").hexdigest()
                == manifest["assets"][name]
            )
    return manifest["assets"]["libggml-metal.so"]


def _errors(values):
    absolute, relative = map(float, values)
    _require(0 <= absolute <= 2e-5 and 0 <= relative <= 5e-5)
    return absolute, relative


def grade(lines, host):
    """Reconstruct both numeric gates and independent crossover votes per width."""
    _require(len(lines) == 35)
    caps = json.loads(lines[0])
    _require(
        caps["gpu"] == host["chip"]
        and caps["unified"] is True
        and caps["apple7"] is True
        and caps["simd"] == 32
        and type(caps["threads"]) is int
        and caps["threads"] >= 128
        and type(caps["ram"]) is int
        and caps["ram"] >= host["ram_bytes"] >= 16 << 30
        and type(caps["working_set"]) is int
        and caps["working_set"] >= 1 << 30
    )
    rows = iter(lines[1:])
    for n in (1024, 2048):
        for width, samples in ((32, 9), (64, 12), (2080, 18)):
            fields = next(rows).split()
            _require(
                len(fields) == 9
                and list(map(int, fields[:4])) == [n, width, samples, n * 4096]
                and fields[6:] == ["true"] * 3
            )
            _errors(fields[4:6])
    results = {}
    for n in (2048, 1024):
        times = {1: [], 8: []}
        for i, group in enumerate(ORDER):
            fields = next(rows).split()
            _require(
                len(fields) == 9
                and list(map(int, fields[:3])) == [n, i, group]
                and fields[7:] == ["true", "true"]
            )
            error = _errors(fields[4:6])
            ms = float(fields[3])
            mismatch = int(fields[6])
            _require(
                0 < ms < 10000
                and 0 <= mismatch <= n * 4096
                and (group == 8 or (error == (0, 0) and mismatch == 0))
            )
            if i >= 2:
                times[group].append(ms)
        vector, matrix = times.values()
        ratio = statistics.median(matrix) / statistics.median(vector)
        wins = sum(m < v for v, m in zip(vector, matrix, strict=True))
        spread = max(vector) / min(vector)
        stable = max(matrix) / min(matrix) <= 1.2 and spread <= 1.2
        results[str(n)] = dict(
            vector_ms=statistics.median(vector),
            matrix_ms=statistics.median(matrix),
            ratio=ratio,
            wins=wins,
            stable=stable,
            enabled=stable and ratio <= 0.7 and wins >= 5,
        )
    return dict(device=caps, widths=results)


def eligible(host, budget, reader):
    """Never change model precision, a manual batch choice, draft or CPU policy."""
    ram = host.get("ram_bytes") or 0
    return bool(
        reader
        and reader.variant == pm.VARIANT
        and reader.metal
        and reader.prefill == pm.COLD_MODE
        and reader.microbatch == 2048
        and reader.row_mib == 64
        and not reader.draft
        and not reader.feedback
        and host.get("arch") == "arm64"
        and host.get("os", "").startswith("macOS ")
        and (host.get("chip") or "").startswith("Apple M")
        and (host.get("gpu_cores") or 0) > 0
        and 12 << 30 <= budget <= ram - (4 << 30)
    )


def calibrate(folder, host, budget, reader, *, record=None):
    """A probe failure always leaves the existing vector dispatch available."""
    if not eligible(host, budget, reader):
        return dict(rows=[], reason="Existing profile")
    if memory.pressure() != 1:
        return dict(rows=[], reason="Memory pressure or unavailable telemetry")
    try:
        digest = _verify(folder)
        completed = subprocess.run(
            [folder / name for name in ASSETS[:3]],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin"},
            timeout=45,
            check=True,
        )
        lines = completed.stdout.decode("utf-8").splitlines()
        if record is not None:
            record["lines"] = lines
        report = grade(lines, host)
        if memory.pressure() != 1:
            return dict(rows=[], reason="Memory pressure after calibration")
        rows = [n for n in (1024, 2048) if report["widths"][str(n)]["enabled"]]
        return dict(
            report,
            rows=rows,
            module=digest,
            reason="Local crossover passed" if rows else "No stable speedup",
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        subprocess.SubprocessError,
    ) as exc:
        if record is not None and isinstance(exc, subprocess.SubprocessError):
            record["partial"] = (
                (getattr(exc, "stdout", None) or b"")
                .decode("utf-8", "replace")
                .splitlines()
            )
        return dict(
            rows=[], reason="Calibration unavailable: " + type(exc).__name__
        )


@dataclasses.dataclass(frozen=True)
class CalibratedReader(pm.Reader):
    """Pass the approved mask only to the private child, never to the parent."""

    gpu: str = ""
    widths: tuple = ()
    launch_rows: list[int] = dataclasses.field(
        default_factory=list, compare=False, repr=False
    )

    def configure(self, argv):
        command = super().configure(argv)
        widths = self.widths if memory.pressure() == 1 else ()
        # Worker construction holds the backend lock. Use this single sample
        # for the child and its disk namespace until the next replacement.
        self.launch_rows[:] = widths
        return [
            "/usr/bin/env",
            "EVON_MMA_GPU=" + self.gpu,
            "EVON_MMA_ROWS=" + ",".join(map(str, widths)),
            *command,
        ]


def configure(backend, host, budget, *, record=None):
    """Partition persistent prefix states by calibrated execution and OS build."""
    from evoninfer import hardware

    reader = backend.reader
    folder = Path(backend.binary).parent
    if not (folder / MARKER).is_file():
        return backend
    report = calibrate(folder, host, budget, reader, record=record)
    report["os_build"] = hardware.os_build()
    backend.profile["metal_calibration"] = report
    if eligible(host, budget, reader):
        backend.reader = CalibratedReader(
            **dataclasses.asdict(reader),
            gpu=host["chip"],
            widths=tuple(report["rows"]),
        )
        backend.profile["metal_launch_rows"] = backend.reader.launch_rows
        if backend.store is not None:
            backend.store.profile.extend(
                [
                    CACHE_NAMESPACE,
                    host["chip"],
                    report["os_build"],
                    backend.reader.launch_rows,
                ]
            )
    return backend


def _build(args, profile, host, total):
    backend = ORIGINAL.build(args, profile, host, total)
    try:
        return configure(backend, host, total)
    except BaseException:
        backend.guard.close()
        backend.close()
        raise


def register():
    """Install the compiled-in adapter only for a staged self-calibrating reader."""
    for key in ("EVON_MMA_ROWS", "EVON_MMA_GPU"):
        os.environ.pop(key, None)
    if (config.paged_dir(config.build_dir()) / MARKER).is_file():
        provider = dataclasses.replace(ORIGINAL, build=_build)
        providers.REGISTRY[provider.name] = provider
        providers.PAGED = provider
