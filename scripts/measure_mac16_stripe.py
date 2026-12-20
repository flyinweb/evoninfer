"""AX-03. Run the private four-wide Metal prefill reader on both 32K tasks."""

import sys
from pathlib import Path
from unittest.mock import patch

import measure_mac16_gqa as reader
from perf_journal import ROOT

from evoninfer import config

FOLDER = ROOT / ".build/thin/stripe4/llama"


if __name__ == "__main__":
    study = reader.study
    if sys.argv[1] == "--worker":
        with (
            patch.object(config, "paged_dir", lambda build: FOLDER),
            patch.dict(study.pm.LONG_BATCHES, {study.pm.COLD_MODE: 2048}),
        ):
            raise SystemExit(study.serial.worker())
    with (
        patch.object(reader, "FOLDER", FOLDER),
        patch.object(study, "__file__", __file__),
        patch.object(study.screen_mac16, "server", reader.verified),
    ):
        study.run(Path(sys.argv[1]), 2048)
