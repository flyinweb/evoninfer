"""AX-03/04. Validate guarded Metal and reconstructed weights on an isolated API."""

import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_short_admission as admission
import measure_stable_mac16 as warm
import perf_cores
from check_agent_32k import require
from perf_journal import ROOT

from evoninfer import config
from evoninfer import frozen_pack as pack

STAGE = ROOT / ".build/release08"
FOLDER = STAGE / "guarded/llama"
EXPERT = STAGE / "expert" / pack.FIRST
NGRAM = STAGE / "expert" / pack.SECOND


def worker():
    """Select both verified shards before constructing the backend and prefix store."""
    pm = warm.study.pm
    files = pm.files

    def select(directory, variant=pm.VARIANT):
        if variant != pm.VARIANT:
            return files(directory, variant)
        return [EXPERT, NGRAM]

    with (
        patch.object(config, "paged_dir", lambda build: FOLDER),
        patch.object(pm, "files", select),
        patch.object(
            warm.study.serial.fields.mixed,
            "worker",
            warm.study.screen_mac16.worker,
        ),
        patch.dict(os.environ, EVON_FROZEN_MMA="iq1-expert-v1"),
    ):
        return warm.study.serial.worker()


@contextmanager
def isolated(driver, tier, target_only, data, **kwargs):
    """Retain dispatch metadata only. Never persist paths or worker stderr."""
    launch = subprocess.Popen
    with tempfile.TemporaryFile() as trace:

        def start(argv, *args, **options):
            if "--worker" in argv:
                options["stderr"] = trace
            return launch(argv, *args, **options)

        try:
            with (
                patch.object(admission, "perf_host", perf_cores),
                patch.object(subprocess, "Popen", start),
                admission.guarded(
                    warm.stable, driver, tier, target_only, data, **kwargs
                ) as client,
            ):
                yield client
                rows = subprocess.check_output(
                    ["ps", "-axo", "pid=,ppid=,comm="], text=True
                ).splitlines()
                tree = [row.split(None, 2) for row in rows if row.strip()]
                children = {
                    pid for pid, parent, _ in tree if parent == str(os.getpid())
                }
                (pid,) = [
                    pid
                    for pid, parent, cmd in tree
                    if parent in children and cmd.endswith("/llama-server")
                ]
                opened = subprocess.check_output(
                    ["/usr/sbin/lsof", "-nP", "-p", pid, "-Fn"], text=True
                ).splitlines()
                data["mapped_pack"] = all(
                    "n" + str(p) in opened for p in (EXPERT, NGRAM)
                )
        finally:
            trace.seek(0)
            data["dispatch"] = [
                line.strip().decode("ascii")
                for line in trace
                if line.startswith(b"EvonInfer IQ1 Metal ")
            ]
        require(
            data["mapped_pack"]
            and "EvonInfer IQ1 Metal matrix rows=2048" in data["dispatch"]
            and not any("fallback" in line for line in data["dispatch"]),
            "Missing guarded dispatch or weight mapping",
        )


def run(output):
    """Check both reconstructed shards before starting an isolated server."""
    pack.verify(EXPERT, pack.EXPERT)
    pack.verify(NGRAM, pack.NGRAM)
    with (
        patch.dict(os.environ, AX03_STABLE="guarded"),
        patch.dict(warm.FOLDERS, {"guarded": FOLDER}),
        patch.object(warm.study, "__file__", __file__),
        patch.object(warm.study, "PACK", EXPERT),
        patch.object(warm.study.screen_mac16, "server", isolated),
    ):
        warm.study.run(output, 2048)


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    run(Path(sys.argv[1]))
