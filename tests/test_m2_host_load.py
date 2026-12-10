"""Cover process ownership and contention checks on a shared benchmark host."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiments.host_load import contention, outside_cpu  # noqa: E402


def test_external_cpu_includes_siblings_and_excludes_nested_model_workers():
    rows = [
        (1, 0, 1),
        (10, 1, 2),
        (20, 10, 3),
        (21, 10, 400),
        (22, 20, 100),
        (23, 22, 600),
        (25, 1, 50),
    ]
    assert outside_cpu(rows, 20) == {"total_cpu_pct": 450, "max_cpu_pct": 400}


def test_transients_and_sustained_external_activity():
    def observations(*values):
        return [{"total_cpu_pct": value} for value in values]

    assert not contention(observations(400, 99, 300), 300)
    assert contention(observations(99, 300, 400), 300)
