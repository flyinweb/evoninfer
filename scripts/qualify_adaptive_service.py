"""Grade the current service limits independently of historical study verdicts."""

import json
import sys
from pathlib import Path

import measure_adaptive_mma as adaptive
from check_agent_32k import require
from check_mac16_targets import COLD_LIMIT_S, cold_pass
from perf_journal import load


def assess(paths):
    """Bind each observation to the same reader, weights and service profile."""
    results = []
    seen = set()
    hashes = set()
    control = None
    for path in paths:
        report = adaptive.audit(path)
        raw = load(path / "cases.json")
        receipt = load(path / "receipt.json")
        identity = (
            receipt["inputs_sha256"],
            receipt["hardware"],
            receipt["os_build"],
            raw["startup"]["active"],
        )
        if control is None:
            control = identity
        service = raw["startup"]["id"]
        digest = receipt["case_sha256"]
        require(
            identity == control
            and service not in seen
            and digest not in hashes,
            "Duplicate service or changed inputs",
        )
        seen.add(service)
        hashes.add(digest)
        warm = report["warm"]
        results.append(
            dict(
                attempt=path.name,
                cold_s={k: v["first_s"] for k, v in report["cold"].items()},
                cold_pass=cold_pass(report),
                increment_pass=set(warm) == {"agent", "code"}
                and all(
                    v["new_input"] == 1024
                    and v["wall_s"] > 0
                    and v["output"] / v["wall_s"] > 30
                    for v in warm.values()
                ),
                output_per_s={k: v["output_per_s"] for k, v in warm.items()},
                exact_streams=report["matched_stream"],
                peak_bytes=report["peak_bytes"],
            )
        )
    return dict(
        cold_limit_s=COLD_LIMIT_S,
        observations=results,
        source_speed_pass=len(results) >= 2
        and all(
            v["cold_pass"] and v["increment_pass"] and v["exact_streams"]
            for v in results
        ),
        product_qualified=False,
    )


if __name__ == "__main__":
    result = assess([Path(p) for p in sys.argv[1:]])
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["source_speed_pass"]:
        raise SystemExit("Two independent matching service runs must pass")
