"""AX-03. Measure the stock and private register readers in both orders."""

import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import measure_mac16_gqa as reader
import perf_host
from check_agent_32k import require
from measure_mac16_stripe import FOLDER
from measure_thin_metal import BASE, verify
from perf_journal import load, save, utc

from evoninfer import config, memory

ORDER = ("stock", "stripe", "stripe", "stock")
study = reader.study


@contextmanager
def stock(driver, tier, target_only, data, **kwargs):
    """Verify the control through the same process tree after timing."""
    with reader.SERVER(driver, tier, target_only, data, **kwargs) as client:
        yield client
        data["metal_sha256"] = verify(BASE, 2048)


def run(path):
    """Keep a fresh worker, profile store and model context for every arm."""
    require(not path.exists(), "Output exists")
    arms = []
    for name in ORDER:
        arm = dict(name=name, started=utc())
        arms.append(arm)
        save(path, dict(arms=arms))
        before = perf_host.sample()
        time.sleep(2)
        arm["idle"] = perf_host.interval(before, perf_host.sample())
        require(
            arm["idle"]
            and arm["idle"]["host_busy_fraction"] <= 0.6
            and memory.pressure() == 1,
            "Busy host before arm",
        )
        start = perf_host.sample()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "trial.json"
            try:
                with (
                    patch.dict(os.environ, AX03_ARM=name),
                    patch.object(reader, "FOLDER", FOLDER),
                    patch.object(study, "__file__", __file__),
                    patch.object(
                        study.screen_mac16,
                        "server",
                        stock if name == "stock" else reader.verified,
                    ),
                ):
                    study.run(file, 2048)
            finally:
                arm["cpu"] = perf_host.interval(start, perf_host.sample())
                arm["ended"] = utc()
                if file.exists():
                    arm["trial"] = load(file)
                save(path, dict(arms=arms))
        require(
            arm["cpu"]
            and arm["cpu"]["host_busy_fraction"] <= 0.6
            and memory.pressure() == 1,
            "Busy host during arm",
        )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        folder = {"stock": BASE, "stripe": FOLDER}[os.environ["AX03_ARM"]]
        with (
            patch.object(config, "paged_dir", lambda build: folder),
            patch.dict(study.pm.LONG_BATCHES, {study.pm.COLD_MODE: 2048}),
        ):
            raise SystemExit(study.serial.worker())
    run(Path(sys.argv[1]))
