"""Link native diagnostic rows to the API calls carrying the same phase timers."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from perf_journal import save, sha


def timer_key(metrics):
    """Use the two unrounded values copied from the same native response."""
    pair = (metrics["prefill_seconds"], metrics["decode_seconds"])
    if not all(
        type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in pair
    ):
        raise ValueError("Expected two finite nonnegative phase timers")
    return pair


def link_arm(arm, channel):
    """Require a one-to-one match in the same worker; never use nearest times."""
    requests = defaultdict(list)
    ids = set()
    for case in arm["trial"]["cases"]:
        for turn, request in enumerate(case["requests"], 1):
            rid = request["id"]
            if not isinstance(rid, str) or not rid or rid in ids:
                raise ValueError("Missing or duplicate API request ID")
            ids.add(rid)
            requests[timer_key(request["metrics"])].append(
                dict(ticket=case["index"], turn=turn, request_id=rid)
            )
    linked = []
    seen = set()
    for i, event in enumerate(arm[channel]):
        hits = requests.get(timer_key(event), [])
        if len(hits) != 1 or hits[0]["request_id"] in seen:
            raise ValueError(
                "Native phase timers have no unique unused API match"
            )
        seen.add(hits[0]["request_id"])
        linked.append(dict(event_index=i, **hits[0]))
    return dict(
        seed=arm["seed"],
        profile=arm["profile"],
        api_requests=len(ids),
        linked=linked,
    )


def main():
    """Write reproducible links for one complete, checksum-bound trial ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument(
        "--channel", choices=("joint", "formats"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.ledger.with_name("receipt.json").read_bytes())
    digest = sha(args.ledger)
    if receipt["status"] != "complete" or receipt["case_sha256"] != digest:
        raise ValueError("A complete original case ledger is required")
    data = json.loads(args.ledger.read_bytes())
    rows = [
        dict(arm_index=i, **link_arm(a, args.channel))
        for i, a in enumerate(data["arms"])
        if args.channel in a
    ]
    if not rows or not any(r["linked"] for r in rows):
        raise ValueError("No linked native events in this ledger")
    save(args.output, dict(case_sha256=digest, channel=args.channel, arms=rows))


if __name__ == "__main__":
    main()
