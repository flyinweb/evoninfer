"""AX-03. Test local attention contrasts in saved Metal command-buffer timings."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from check_agent_32k import require
from check_mma_timeline import decode
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha
from steady_mma_report import TASKS, decide

SOURCE = (
    ROOT
    / "docs/performance/experiments/mac16-steady-timeline/attempts/20261219T210628Z-7d9345c3"
)
CENTERS = (10, 12, 14, 16, 18)


def median(values):
    """Require both sides of each matched four-graph window."""
    require(len(values) == 4, "Incomplete median window")
    return statistics.median(values)


def windows(values):
    """Compare the same range positions without splitting by observed latency."""
    require(len(values) == 12, "Expected twelve full graphs")
    early = median(values[:4])
    late = median(values[-4:])
    return dict(early=early, late=late, late_over_early=late / early)


def analyze(records):
    """Track the five repeated interior triplets, excluding both boundary ranges."""
    groups = defaultdict(list)
    for row, _ in records:
        groups[row.graph].append(row)
    graphs = [
        sorted(groups[key], key=lambda r: r.first)
        for key in sorted(groups)
        if max(r.tokens for r in groups[key]) == 2048
    ]
    require(len(graphs) == 12, "Changed prompt partitions")
    signatures = {tuple(r[1:9] for r in graph) for graph in graphs}
    require(len(signatures) == 1, "Changed operation mix")
    measures = []
    for graph in graphs:
        require(len(graph) == 21, "Changed command partitions")
        for i in range(9, 20):
            expected = (6, 27, 1, 1) if i in CENTERS else (6, 24, 0, 2)
            r = graph[i]
            require(
                r.tokens == 2048
                and r[5:9] == expected
                and r.success == 1
                and 0 < r.start_ns < r.end_ns,
                "Unexpected interior range",
            )
        spans = [(r.end_ns - r.start_ns) / 1e6 for r in graph]
        middle = [spans[i] for i in CENTERS]
        neighbors = [(spans[i - 1] + spans[i + 1]) / 2 for i in CENTERS]
        measures.append(
            dict(
                center_ms=statistics.median(middle),
                flank_ms=statistics.median(neighbors),
                paired_ratio=statistics.median(
                    [x / y for x, y in zip(middle, neighbors, strict=True)]
                ),
            )
        )
    summary = {key: windows([m[key] for m in measures]) for key in measures[0]}
    return dict(**summary, graphs=measures)


def run():
    """Require an intact, fully admitted source. Never mix in rejected histories."""
    prior = decide(SOURCE)
    require(
        prior["accepted_diagnostic"]
        and prior == load(SOURCE.parents[1] / "audit.json"),
        "Source diagnostic changed",
    )
    data = load(SOURCE / "cases.json")
    results = {
        mode + "_" + case["kind"]: analyze(decode(case["calls"][0]))
        for mode in ("cold", "warm")
        for case in data[mode]
    }
    require(tuple(results) == TASKS, "Missing history")
    contrasts = [r["paired_ratio"]["late_over_early"] for r in results.values()]
    return dict(
        histories=results,
        attention_contrast=all(c >= 1.05 for c in contrasts),
        common_slowdown=all(
            r["flank_ms"]["late_over_early"] > 1.05 for r in results.values()
        ),
        product_qualified=False,
    )


def audit(path):
    """Replay every source range and verify the stored summary and script digests."""
    study = path.parents[1]
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    inputs = load(path / "receipt.json")["inputs_sha256"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-range-contrast-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/attribute_mma_ranges.py",
            "{output}",
        ]
        and inputs["source"] == sha(SOURCE / "cases.json")
        and inputs["driver"] == sha(Path(__file__))
        and all(sha(ROOT / plan["inputs"][k]) == v for k, v in inputs.items()),
        "Unbound contrast study",
    )
    result = run()
    require(result == load(path / "cases.json"), "Changed contrast report")
    return {
        k: v
        if k != "histories"
        else {
            name: {
                field: item for field, item in row.items() if field != "graphs"
            }
            for name, row in v.items()
        }
        for k, v in result.items()
    }


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2, allow_nan=False))
    else:
        save(Path(sys.argv[1]), run())
