"""Require independent opposite orders before advancing the 64-row kernel."""

import json
import sys
from pathlib import Path

from check_agent_32k import require
from check_dense_tiles import audit
from perf_journal import ROOT, load, sha


def check(second):
    """Verify both original ledgers, all binary identities and each timing gate."""
    study = second.parent.parent
    plan = load(study / "plan.json")
    first = ROOT / Path(plan["inputs"]["prior"]).parent
    before, after = [load(p / "receipt.json") for p in (first, second)]
    hashes = dict(after["inputs_sha256"])
    for key in ("prior", "prior_receipt", "crossover"):
        require(
            hashes.pop(key) == sha(ROOT / plan["inputs"][key]),
            "Crossover input changed",
        )
    require(
        first / "receipt.json" == ROOT / plan["inputs"]["prior_receipt"]
        and first / "cases.json" == ROOT / plan["inputs"]["prior"]
        and hashes == before["inputs_sha256"]
        and before["hardware"] == after["hardware"]
        and before["os_build"] == after["os_build"]
        and before["ended_at"] <= after["started_at"]
        and before["command"][-2:] == ["wide", "ba"]
        and after["command"][-2:] == ["wide", "ab"],
        "Mismatched hardware, frozen inputs or order",
    )
    runs = [audit(p) for p in (first, second)]
    require(all(r["journal_eligible"] for r in runs), "Diagnostic-only input")
    jobs = {}
    for job in ("agent", "code"):
        records = [
            run["arms"][variant]["jobs"][job]
            for run in runs
            for variant in ("base", "wide")
        ]
        require(
            len({(r["prompt"], r["tokens"]) for r in records}) == 1,
            "Mismatched prompt or answer length",
        )
        jobs[job] = {
            field: 1
            - sum(r[field] for r in records[1::2])
            / sum(r[field] for r in records[::2])
            for field in ("cold_s", "wall_s")
        }
    return dict(
        passes_both_orders=all(r["advance_to_reverse_order"] for r in runs),
        pooled_reduction_by_job=jobs,
        orders=runs,
    )


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2, allow_nan=False))
