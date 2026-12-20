"""AX-03. Collect a complete stream reference on the frozen research reader."""

import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_short_admission as admission
import measure_stable_mac16 as warm
import perf_cores
from check_agent_32k import require
from measure_frozen_mma import verify_reference


def mapped(opened, paths):
    """lsof reports the resolved pathname of an open symlink target."""
    first, second = (path.resolve(strict=True) for path in paths)
    return first != second and all(
        "n" + str(p) in opened for p in (first, second)
    )


@contextmanager
def isolated(driver, tier, target_only, data, **kwargs):
    """Use the same disclosure and per-request load checks as the guarded arm."""
    with (
        patch.object(admission, "perf_host", perf_cores),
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
        first = warm.study.PACK
        second = first.with_name("evon-00002-of-00002.gguf")
        data["mapped_pack"] = mapped(opened, (first, second))
        require(data["mapped_pack"], "Missing reference weight mapping")


if __name__ == "__main__":
    verify_reference()
    with (
        patch.dict(os.environ, AX03_STABLE="mma"),
        patch.object(warm.study, "__file__", warm.__file__),
        patch.object(warm.study.screen_mac16, "server", isolated),
    ):
        warm.study.run(Path(sys.argv[1]), 2048)
